import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.ai.services.chat_service import ChatAnswer
from app.cache.analytics_cache import AnalyticsResponseCache
from app.cache.answers import AnswerCache, AnswerWrite, text_answer
from app.cache.classifier import (
    DOCUMENTATION,
    GENERAL,
    LIVE_ANALYTICS,
    MIXED,
    STABLE_FAQ,
    RequestClassifier,
)
from app.cache.conversation import ConversationState
from app.cache.fast_path import FastPath, RouteHandlers, TurnContext
from app.cache.memory import FailingCacheStore, MemoryCacheStore
from app.cache.metrics import CacheMetrics
from app.cache.retrieval import CachingRetriever, RetrievalIdentity
from app.cache.workflow import AssistanceWorkflow
from app.clients.django import DjangoClient
from app.core.config import Settings
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import LLMResponse, SelectedToolCall, TokenUsage
from app.main import app
from app.retrieval.access import PUBLIC_SCOPE, STAFF_SCOPE
from app.retrieval.schemas import ChunkMetadata, RetrievalRequest, RetrievedChunk
from app.schemas.analytics import AnalyticsAnswer, AnalyticsData, AnalyticsEnvelope
from app.schemas.assistant import ChatData, ChatEnvelope
from app.tools.django_analytics import MetricFacts, ToolResult

_SMA = "What is an SMA?"
_VARIANCE = "What is variance?"
_FORMULA = "Which volatility formula does the project use?"
_BANDS = "Show AAPL's latest bollinger bands."
_COMPARE = "Compare volatility and returns for these three instruments and explain the difference."
_GENERAL = "Explain the last upload"


def _settings(**overrides: object) -> Settings:
    payload: dict[str, object] = {
        "cache_enabled": True,
        "cache_answer_ttl_seconds": 60,
        "cache_retrieval_ttl_seconds": 60,
        "cache_analytics_ttl_seconds": 30,
        "cache_conversation_ttl_seconds": 60,
        "cache_knowledge_version": "v1",
        "cache_analytics_version": "a1",
        "llm_provider": "xai",
        "llm_model_id": "configured-model",
    }
    payload.update(overrides)
    return Settings.model_validate(payload)


def _turn(message: str, user_id: str = "21", scope: str = PUBLIC_SCOPE) -> TurnContext:
    return TurnContext(
        message=message,
        conversation_id="chat-1",
        request_id="request-1",
        user_id=user_id,
        access_scope=scope,
        provider="xai",
        model="configured-model",
    )


def _chat(text: str) -> ChatAnswer:
    return ChatAnswer(
        response=LLMResponse(
            text=text,
            provider="xai",
            model="configured-model",
            finish_reason="stop",
            usage=TokenUsage(input_tokens=2, output_tokens=3, total_tokens=5),
            request_id="request-1",
            duration_seconds=0.2,
        ),
        conversation_id="chat-1",
    )


class _Counters:
    def __init__(self) -> None:
        self.faq = 0
        self.document = 0
        self.live = 0
        self.workflow = 0

    def handlers(self) -> RouteHandlers:
        return RouteHandlers(
            live=self._live,
            document=self._document,
            faq_model=self._faq,
            workflow=self._workflow,
        )

    async def _faq(self) -> ChatAnswer:
        self.faq += 1
        return _chat("variance is a spread")

    async def _document(self) -> ChatAnswer:
        self.document += 1
        return _chat("the guide uses close-to-close volatility")

    async def _live(self) -> AnalyticsAnswer:
        self.live += 1
        return AnalyticsAnswer(
            answer="bands",
            intent="analytics",
            data=AnalyticsData(instrument_symbol="AAPL"),
            status="completed",
        )

    async def _workflow(self) -> ChatAnswer:
        self.workflow += 1
        return _chat("full workflow")


def _path(
    store: MemoryCacheStore | FailingCacheStore, settings: Settings | None = None
) -> FastPath:
    return FastPath(store, store.metrics, settings or _settings())


def test_fast_path_classification_matches_the_four_examples() -> None:
    classifier = RequestClassifier()
    assert classifier.classify("What is a moving average?") == STABLE_FAQ
    assert classifier.classify(_SMA) == STABLE_FAQ
    assert classifier.classify(_FORMULA) == DOCUMENTATION
    assert classifier.classify(_BANDS) == LIVE_ANALYTICS
    assert classifier.classify(_COMPARE) == MIXED
    assert classifier.classify(_GENERAL) == GENERAL
    assert classifier.classify("Show the volume indicator for ACME") == LIVE_ANALYTICS


def test_exact_answer_miss_then_hit_skips_the_model() -> None:
    store = MemoryCacheStore(CacheMetrics())
    path = _path(store)
    counters = _Counters()
    first = asyncio.run(path.respond(_turn(_VARIANCE), counters.handlers()))
    second = asyncio.run(path.respond(_turn(_VARIANCE), counters.handlers()))
    first_body = _chat_body(first)
    second_body = _chat_body(second)
    assert first_body.response == "variance is a spread"
    assert second_body.response == "variance is a spread"
    assert counters.faq == 1
    assert store.metrics.hits >= 1
    assert store.metrics.time_saved_ms >= 0


def test_curated_faq_does_not_call_the_model() -> None:
    store = MemoryCacheStore(CacheMetrics())
    counters = _Counters()
    path = _path(store)
    answer = asyncio.run(path.respond(_turn(_SMA), counters.handlers()))
    body = _chat_body(answer)
    assert body.provider == "curated"
    assert "simple moving average" in body.response
    assert counters.faq == 0


def test_documentation_cache_hit_and_miss() -> None:
    store = MemoryCacheStore(CacheMetrics())
    path = _path(store)
    counters = _Counters()
    asyncio.run(path.respond(_turn(_FORMULA), counters.handlers()))
    asyncio.run(path.respond(_turn(_FORMULA), counters.handlers()))
    assert counters.document == 1
    assert store.metrics.hits >= 1


def test_general_questions_are_not_cached() -> None:
    store = MemoryCacheStore(CacheMetrics())
    path = _path(store)
    counters = _Counters()
    asyncio.run(path.respond(_turn(_GENERAL), counters.handlers()))
    asyncio.run(path.respond(_turn(_GENERAL), counters.handlers()))
    assert counters.document == 2
    assert counters.faq == 0


def test_prompt_version_invalidates_an_exact_answer() -> None:
    store = MemoryCacheStore(CacheMetrics())
    counters = _Counters()
    asyncio.run(_path(store, _settings()).respond(_turn(_VARIANCE), counters.handlers()))
    second = _settings(cache_prompt_version="basic_chat_v9")
    asyncio.run(_path(store, second).respond(_turn(_VARIANCE), counters.handlers()))
    assert counters.faq == 2


def test_answer_cache_blocks_a_different_scope() -> None:
    metrics = CacheMetrics()
    store = MemoryCacheStore(metrics)
    cache = AnswerCache(store, metrics)
    key = "mda-ai:answer:fixed"
    asyncio.run(
        cache.write(AnswerWrite(key, _chat("staff only"), STAFF_SCOPE, "", 60, 10)),
    )
    found = asyncio.run(cache.read(key, PUBLIC_SCOPE, "21"))
    assert found is None
    assert metrics.blocked == 1


def test_answer_cache_can_be_invalidated() -> None:
    metrics = CacheMetrics()
    store = MemoryCacheStore(metrics)
    cache = AnswerCache(store, metrics)
    key = "mda-ai:answer:fixed"
    asyncio.run(cache.write(AnswerWrite(key, _chat("kept"), PUBLIC_SCOPE, "", 60, 4)))
    asyncio.run(cache.invalidate(key))
    assert asyncio.run(cache.read(key, PUBLIC_SCOPE, "21")) is None


def test_retrieval_hit_miss_and_version_and_scope() -> None:
    metrics = CacheMetrics()
    store = MemoryCacheStore(metrics)
    calls = {"count": 0}

    class _Inner:
        async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
            del request
            calls["count"] += 1
            return [_retrieved(PUBLIC_SCOPE)]

    identity = _identity("v1")
    retriever = CachingRetriever(_Inner(), store, identity, 60, metrics)
    request = RetrievalRequest(query="volatility formula", access_scope=PUBLIC_SCOPE)
    first = asyncio.run(retriever.retrieve(request))
    second = asyncio.run(retriever.retrieve(request))
    bumped = CachingRetriever(_Inner(), store, _identity("v2"), 60, metrics)
    asyncio.run(bumped.retrieve(request))
    staff = asyncio.run(
        retriever.retrieve(RetrievalRequest(query="volatility formula", access_scope=STAFF_SCOPE))
    )
    assert first[0].content == second[0].content
    assert calls["count"] == 3
    assert staff[0].document_id == "guide"
    assert metrics.hits >= 1


def test_retrieval_does_not_return_staff_chunks_to_a_public_scope() -> None:
    from app.cache.retrieval import StoredChunk, StoredRetrieval, retrieval_key

    metrics = CacheMetrics()
    store = MemoryCacheStore(metrics)
    identity = _identity("v1")
    request = RetrievalRequest(query="staff only guide", access_scope=PUBLIC_SCOPE)
    leaked = _retrieved(STAFF_SCOPE)
    payload = StoredRetrieval(
        scope=PUBLIC_SCOPE,
        stored_at=time.time(),
        chunks=[
            StoredChunk(
                document_id=leaked.document_id,
                chunk_id=leaked.chunk_id,
                source=leaked.source,
                section=leaked.section,
                content=leaked.content,
                score=leaked.score,
                dense_rank=leaked.dense_rank,
                sparse_rank=leaked.sparse_rank,
                fused_rank=leaked.fused_rank,
                metadata=leaked.metadata,
                access_scope=STAFF_SCOPE,
            )
        ],
    )
    asyncio.run(store.set(retrieval_key(request, identity), payload.model_dump_json(), 60))
    calls = {"count": 0}

    class _Inner:
        async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
            del request
            calls["count"] += 1
            return [_retrieved(PUBLIC_SCOPE)]

    retriever = CachingRetriever(_Inner(), store, identity, 60, metrics)
    found = asyncio.run(retriever.retrieve(request))
    assert calls["count"] == 1
    assert found[0].metadata.access_scope == PUBLIC_SCOPE
    assert metrics.blocked >= 1


def test_analytics_hit_miss_expiry_isolation_and_parameters() -> None:
    clock = {"now": 1_000.0}
    metrics = CacheMetrics()
    store = MemoryCacheStore(metrics, clock=lambda: clock["now"])
    cache = AnalyticsResponseCache(store, metrics, 30, "a1", clock=lambda: clock["now"])
    call = SelectedToolCall(name="get_moving_average", arguments={"instrument_symbol": "AAPL"})
    other = SelectedToolCall(name="get_moving_average", arguments={"instrument_symbol": "MSFT"})
    result = _tool("AAPL")
    key = cache.key("21", call)
    asyncio.run(cache.write(key, "21", result, 12))
    hit = asyncio.run(cache.read(key, "21"))
    assert hit is not None
    assert hit.facts.instrument_symbol == "AAPL"
    assert asyncio.run(cache.read(key, "22")) is None
    assert cache.key("22", call) != key
    assert asyncio.run(cache.read(cache.key("21", other), "21")) is None
    clock["now"] = 1_040.0
    asyncio.run(store.set(key, _aged_analytics(), 1_000))
    assert asyncio.run(cache.read(key, "21")) is None
    assert metrics.stale == 1


def test_duplicate_misses_call_the_producer_once() -> None:
    metrics = CacheMetrics()
    store = MemoryCacheStore(metrics)
    cache = AnswerCache(store, metrics)
    calls = {"count": 0}

    async def produce() -> ChatAnswer:
        calls["count"] += 1
        await asyncio.sleep(0.05)
        return _chat("once")

    async def both() -> tuple[ChatAnswer, ChatAnswer]:
        first, second = await asyncio.gather(
            cache.fill("shared", PUBLIC_SCOPE, "21", 60, produce),
            cache.fill("shared", PUBLIC_SCOPE, "21", 60, produce),
        )
        return first, second

    first, second = asyncio.run(both())
    assert calls["count"] == 1
    assert first.response.text == second.response.text == "once"


def test_redis_unavailable_and_timeout_still_answer() -> None:
    for error_type in (RedisConnectionError, TimeoutError):
        store = FailingCacheStore(CacheMetrics(), error_type)
        counters = _Counters()
        answer = asyncio.run(_path(store).respond(_turn(_VARIANCE), counters.handlers()))
        body = _chat_body(answer)
        assert body.response == "variance is a spread"
        assert counters.faq == 1
        assert store.metrics.failures >= 1


def test_mixed_route_uses_the_workflow_when_cache_fails() -> None:
    store = FailingCacheStore(CacheMetrics(), RedisConnectionError)
    counters = _Counters()
    answer = asyncio.run(_path(store).respond(_turn(_COMPARE), counters.handlers()))
    assert counters.workflow == 1
    assert counters.live == 0
    body = _chat_body(answer)
    assert body.response == "full workflow"


def test_live_route_does_not_use_the_exact_answer_cache() -> None:
    store = MemoryCacheStore(CacheMetrics())
    counters = _Counters()
    first = asyncio.run(_path(store).respond(_turn(_BANDS), counters.handlers()))
    asyncio.run(_path(store).respond(_turn(_BANDS), counters.handlers()))
    assert counters.live == 2
    assert _live_body(first).intent == "analytics"


def test_conversation_state_is_scoped_to_the_user_and_omits_the_question() -> None:
    store = MemoryCacheStore(CacheMetrics())
    state = ConversationState(store, 60)
    asyncio.run(state.remember("21", "shared", STABLE_FAQ))
    own = asyncio.run(state.read("21", "shared"))
    other = asyncio.run(state.read("22", "shared"))
    assert own is not None
    assert own.route == STABLE_FAQ
    assert other is None
    raw = asyncio.run(store.get(state._key("21", "shared")))
    assert _SMA not in raw
    assert "bearer" not in raw


def test_metrics_track_routes_and_hit_ratio() -> None:
    metrics = CacheMetrics()
    metrics.record(0.01, True)
    metrics.record(0.02, False)
    metrics.route(STABLE_FAQ)
    metrics.route(MIXED)
    assert metrics.hit_ratio() == 0.5
    assert metrics.latency_ms == 30
    assert metrics.routes[MIXED] == 1


def test_chat_route_returns_a_curated_sma_without_the_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/auth/me/")
        return httpx.Response(200, json={"id": 21, "username": "alice"})

    app.state.django_client = DjangoClient(
        "http://django.test/",
        transport=httpx.MockTransport(handler),
    )
    app.state.llm_rate_limiter = RateLimiter(10, 60)
    app.state.cache_store = MemoryCacheStore(CacheMetrics())
    app.state.cache_metrics = app.state.cache_store.metrics
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/assistant/chat/",
                json={"message": _SMA, "conversation_id": "chat-1"},
                headers={"Authorization": "Bearer test-access-token"},
            )
    finally:
        for name in (
            "django_client",
            "llm_provider",
            "llm_rate_limiter",
            "cache_store",
            "cache_metrics",
        ):
            if hasattr(app.state, name):
                delattr(app.state, name)

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["provider"] == "curated"
    assert "simple moving average" in body["data"]["response"]
    assert "test-access-token" not in response.text


def test_chat_route_sends_a_comparison_to_the_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_run(self: AssistanceWorkflow, turn: TurnContext) -> ChatAnswer:
        del self
        return text_answer(
            "workflow answer", "xai", "configured-model", turn.conversation_id, turn.request_id
        )

    monkeypatch.setattr(AssistanceWorkflow, "run", fake_run)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": 21, "username": "alice"})

    app.state.django_client = DjangoClient(
        "http://django.test/",
        transport=httpx.MockTransport(handler),
    )
    app.state.llm_rate_limiter = RateLimiter(10, 60)
    app.state.cache_store = MemoryCacheStore(CacheMetrics())
    app.state.cache_metrics = app.state.cache_store.metrics
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/assistant/chat/",
                json={"message": _COMPARE, "conversation_id": "chat-1"},
                headers={"Authorization": "Bearer test-access-token"},
            )
    finally:
        for name in (
            "django_client",
            "llm_provider",
            "llm_rate_limiter",
            "cache_store",
            "cache_metrics",
        ):
            if hasattr(app.state, name):
                delattr(app.state, name)

    assert response.status_code == 200
    assert response.json()["data"]["response"] == "workflow answer"


def _chat_body(result: ChatEnvelope | AnalyticsEnvelope) -> ChatData:
    assert isinstance(result, ChatEnvelope)
    assert result.data is not None
    return result.data


def _live_body(result: ChatEnvelope | AnalyticsEnvelope) -> AnalyticsAnswer:
    assert isinstance(result, AnalyticsEnvelope)
    assert result.data is not None
    return result.data


def _identity(version: str) -> RetrievalIdentity:
    return RetrievalIdentity(
        embedding_model_id="embed",
        sparse_model_id="sparse",
        index_name="market-data-knowledge",
        namespace="approved-docs",
        knowledge_version=version,
        dense_top_k=20,
        sparse_top_k=20,
        final_top_k=8,
        rrf_k=60,
    )


def _retrieved(scope: str) -> RetrievedChunk:
    return RetrievedChunk(
        document_id="guide",
        chunk_id="vol",
        source="Analytics guide",
        section="Volatility",
        content="Close-to-close volatility.",
        score=1,
        dense_rank=1,
        sparse_rank=1,
        fused_rank=1,
        metadata=ChunkMetadata(access_scope=scope),
    )


def _tool(symbol: str) -> ToolResult:
    return ToolResult(
        facts=MetricFacts(metric="sma", instrument_symbol=symbol),
        source_name="GET /api/v1/analytics/moving-average/",
        results=[{"value": 10}],
        maximum_drawdown=0,
    )


def _aged_analytics() -> str:
    from app.cache.analytics_cache import StoredAnalytics

    return StoredAnalytics(
        user_id="21",
        stored_at=1_000.0,
        metric="sma",
        instrument_symbol="AAPL",
        results_json="[]",
    ).model_dump_json()
