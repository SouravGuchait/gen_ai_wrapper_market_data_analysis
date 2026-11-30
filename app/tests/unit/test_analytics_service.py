import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import httpx
import pytest
from pydantic import BaseModel

from app.clients.django import DjangoClient
from app.llm.exceptions import LocalRateLimitError
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMResponse, SelectedToolCall, TokenUsage
from app.retrieval.schemas import ChunkMetadata, RetrievalRequest, RetrievedChunk
from app.security.exceptions import GuardrailBlocked
from app.security.pipeline import GuardrailPipeline
from app.services.analytics_service import (
    AnalyticsAssistant,
    AnalyticsReferenceLookup,
    AnalyticsRequest,
)
from app.tools.django_analytics import AnalyticsToolCatalog, DjangoAnalyticsExecutor
from app.tools.errors import AnalyticsUpstreamError

_TOKEN = "test-access-token"


class _Model:
    def __init__(self, calls: list[SelectedToolCall], text: str) -> None:
        self.provider_name = "xai"
        self.model_id = "configured-model"
        self.calls = calls
        self.text = text
        self.prompts: list[str] = []

    async def generate(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
    ) -> LLMResponse:
        del system_message, config
        self.prompts.append(user_message)
        return LLMResponse(
            text=self.text,
            provider=self.provider_name,
            model=self.model_id,
            finish_reason="stop",
            usage=TokenUsage(input_tokens=3, output_tokens=5, total_tokens=8),
            request_id="provider-request-1",
            duration_seconds=0.01,
        )

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        schema: type[T],
    ) -> T:
        del system_message, user_message, config, schema
        raise RuntimeError("structured output is not used")

    async def complete_with_tools(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        tools: Sequence[type[BaseModel]],
    ) -> list[SelectedToolCall]:
        del system_message, config, tools
        self.prompts.append(user_message)
        return self.calls

    async def aclose(self) -> None:
        return None


class _Retriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.requests: list[RetrievalRequest] = []

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        self.requests.append(request)
        return self.chunks


def _request(message: str) -> AnalyticsRequest:
    return AnalyticsRequest(
        message=message,
        conversation_id="conversation-id",
        config=GenerationConfig(temperature=0.0, max_output_tokens=64, timeout_seconds=5.0),
        request_id="req-1",
        user_id="21",
        bearer_token=_TOKEN,
    )


def _sma_call(**overrides: str | int) -> SelectedToolCall:
    arguments: dict[str, str | int | float | bool] = {
        "instrument_symbol": "AAPL",
        "indicator": "sma",
        "timeframe": "1d",
        "window": 20,
    }
    arguments.update(overrides)
    return SelectedToolCall(name="get_moving_average", arguments=arguments)


def _guide_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        document_id="analytics-business-logic",
        chunk_id="analytics-business-logic#0001",
        source="rag_docs/ANALYTICS_BUSINESS_LOGIC.md",
        section="Instruments",
        content="ACME is listed on XNAS.",
        score=0.5,
        dense_rank=1,
        sparse_rank=1,
        fused_rank=1,
        metadata=ChunkMetadata(document_id="analytics-business-logic"),
    )


def test_sma_preserves_null_warm_up_and_does_not_replace_django_figures() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "results": [
                        {"timestamp": "2024-01-01T00:00:00Z", "sma": None},
                        {"timestamp": "2024-01-02T00:00:00Z", "sma": 191.25},
                    ]
                },
            },
        )

    built = _assistant(handler, [_sma_call()], text="The value is 1.")
    assistant, model = built.assistant, built.model
    answer = asyncio.run(assistant.answer(_request("What is AAPL's last 20-day SMA?")))

    assert answer.intent == "analytics"
    assert answer.status == "completed"
    assert answer.answer == "The value is 1."
    assert answer.data.metric == "sma"
    assert answer.data.instrument_symbol == "AAPL"
    assert answer.data.window == 20
    assert answer.data.results[0]["sma"] is None
    assert answer.data.results[1]["sma"] == 191.25
    assert answer.sources[0].name == "GET /api/v1/analytics/sma/"
    assert seen[0].url.params["window"] == "20"
    assert "start" not in seen[0].url.params
    assert seen[0].headers["authorization"] == f"Bearer {_TOKEN}"
    assert '"sma": null' in model.prompts[-1]
    assert _TOKEN not in model.prompts[-1]


def test_reference_lookup_is_approved_scope_and_not_used_as_a_number() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["exchange_code"] == "XNAS"
        return httpx.Response(200, json={"success": True, "data": {"results": []}})

    call = _sma_call(instrument_symbol="ACME", exchange_code="XNAS")
    built = _assistant(handler, [call], chunks=[_guide_chunk()])
    assistant, model, retriever = built.assistant, built.model, built.retriever
    answer = asyncio.run(assistant.answer(_request("Show the 20-day SMA for ACME")))

    assert retriever.requests[0].access_scope == "approved"
    assert "<untrusted_reference_data>" in model.prompts[0]
    assert "XNAS" in model.prompts[0]
    assert answer.data.results == []
    assert answer.sources[-1].type == "documentation"
    assert answer.sources[-1].name == "Analytics guide"


def test_ambiguous_symbol_asks_for_an_exchange_without_explaining_numbers() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "success": False,
                "message": "symbol is ambiguous",
                "errors": {"exchange_code": "required"},
            },
        )

    built = _assistant(handler, [_sma_call()])
    answer = asyncio.run(built.assistant.answer(_request("What is AAPL's last 20-day SMA?")))

    assert answer.status == "clarification_required"
    assert "exchange_code" in answer.answer
    assert built.model.prompts[-1].startswith("Authenticated user holdings:")
    assert "Reference notes:" in built.model.prompts[-1]
    assert len(built.model.prompts) == 1


def test_upstream_auth_failures_are_not_retried() -> None:
    seen = {"count": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        seen["count"] += 1
        return httpx.Response(403, json={"detail": "other user"})

    built = _assistant(handler, [_sma_call()])
    with pytest.raises(AnalyticsUpstreamError) as error:
        asyncio.run(built.assistant.answer(_request("What is AAPL's last 20-day SMA?")))

    assert error.value.status_code == 403
    assert seen["count"] == 1
    assert _TOKEN not in error.value.message


def test_timeout_empty_and_malformed_django_responses() -> None:
    def timeout(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=httpx.Request("GET", "http://django.test/sma"))

    built = _assistant(timeout, [_sma_call()])
    with pytest.raises(AnalyticsUpstreamError) as error:
        asyncio.run(built.assistant.answer(_request("What is AAPL's last 20-day SMA?")))
    assert error.value.status_code == 504

    def empty(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"success": True, "data": {"results": []}})

    built = _assistant(empty, [_sma_call()], text="Django returned no rows.")
    answer = asyncio.run(built.assistant.answer(_request("What is AAPL's last 20-day SMA?")))
    assert answer.status == "completed"
    assert answer.data.results == []
    assert "No 1d candle aggregation has been made for AAPL" in answer.answer
    assert len(built.model.prompts) == 1

    def malformed(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    built = _assistant(malformed, [_sma_call()])
    with pytest.raises(AnalyticsUpstreamError) as malformed_error:
        asyncio.run(built.assistant.answer(_request("What is AAPL's last 20-day SMA?")))
    assert malformed_error.value.status_code == 502


def test_comparison_runs_two_tool_calls_and_stops_at_two() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url.params["instrument_symbol"]))
        return httpx.Response(
            200,
            json={"success": True, "data": {"results": [{"sma": 10.0}]}},
        )

    calls = [
        _sma_call(instrument_symbol="AAPL"),
        _sma_call(instrument_symbol="MSFT"),
    ]
    built = _assistant(handler, calls, text="AAPL and MSFT use separate Django series.")
    answer = asyncio.run(
        built.assistant.answer(_request("Compare the 20-day SMA for AAPL and MSFT"))
    )

    assert answer.intent == "comparison"
    assert [item.instrument_symbol for item in answer.data.series] == ["AAPL", "MSFT"]
    assert seen == ["AAPL", "MSFT"]

    built = _assistant(handler, [*calls, _sma_call(instrument_symbol="IBM")])
    blocked = asyncio.run(built.assistant.answer(_request("Compare three symbols")))
    assert blocked.status == "unsupported"
    assert seen == ["AAPL", "MSFT"]


def test_one_portfolio_loads_atr_rsi_and_stochastic_from_the_latest_bar() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("/stochastic/"):
            latest = {"timestamp": "2026-04-04T00:00:00Z", "percent_k": 54.4, "percent_d": 53.3}
            early = {"timestamp": "2026-04-01T00:00:00Z", "percent_k": 1.0, "percent_d": 1.0}
        else:
            latest = {"timestamp": "2026-04-04T00:00:00Z", "value": 1.5}
            early = {"timestamp": "2026-04-01T00:00:00Z", "value": 9.9}
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {"results": [{"results": [early, early, early, latest]}]},
            },
        )

    portfolio_id = "8e5fef0f-d80d-49c3-8c15-4002cceded2b"
    calls = [
        SelectedToolCall(
            name="get_volatility_indicators",
            arguments={"portfolio_id": portfolio_id, "indicator": "atr", "timeframe": "1d"},
        ),
        SelectedToolCall(
            name="get_momentum_indicators",
            arguments={"portfolio_id": portfolio_id, "indicator": "rsi", "timeframe": "1d"},
        ),
        SelectedToolCall(
            name="get_momentum_indicators",
            arguments={
                "portfolio_id": portfolio_id,
                "indicator": "stochastic",
                "timeframe": "1d",
            },
        ),
        SelectedToolCall(
            name="get_moving_average",
            arguments={"portfolio_id": portfolio_id, "indicator": "sma", "timeframe": "1d"},
        ),
    ]
    built = _assistant(handler, calls, text="Django latest bars only.")
    answer = asyncio.run(built.assistant.answer(_request("ATR RSI and Stochastic for Core book")))

    assert answer.status == "completed"
    assert seen == [
        "/api/v1/analytics/atr/",
        "/api/v1/analytics/rsi/",
        "/api/v1/analytics/stochastic/",
    ]
    assert "1.5" in built.model.prompts[-1]
    assert "54.4" in built.model.prompts[-1]
    assert "9.9" not in built.model.prompts[-1]


def test_unsupported_questions_and_unapproved_tools_do_not_call_django() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Django analytics was called")

    built = _assistant(handler, [])
    answer = asyncio.run(built.assistant.answer(_request("Show the volume indicator for AAPL")))
    assert answer.intent == "unsupported"
    assert answer.status == "unsupported"
    assert built.model.prompts[0].startswith("Authenticated user holdings:")
    assert "Reference notes:" in built.model.prompts[0]

    built = _assistant(handler, [SelectedToolCall(name="shell", arguments={})])
    with pytest.raises(GuardrailBlocked):
        asyncio.run(built.assistant.answer(_request("What is AAPL's last 20-day SMA?")))


def test_invalid_tool_arguments_do_not_call_django() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Django analytics was called")

    call = SelectedToolCall(
        name="get_moving_average",
        arguments={"instrument_symbol": "AAPL", "indicator": "sma", "timeframe": "1d", "window": 1},
    )
    built = _assistant(handler, [call])
    answer = asyncio.run(built.assistant.answer(_request("What is AAPL's last 20-day SMA?")))
    assert answer.status == "failed"


def test_conceptual_question_uses_the_guide_and_skips_django() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Django analytics was called")

    built = _assistant(
        handler,
        [],
        chunks=[_guide_chunk()],
        text="SMA is the mean of candle closes. Django calculates it.",
    )
    answer = asyncio.run(built.assistant.answer(_request("What is SMA?")))

    assert answer.intent == "conceptual"
    assert answer.status == "completed"
    assert "Django calculates it" in answer.answer
    assert "<untrusted_reference_data>" in built.model.prompts[-1]
    assert answer.data.results == []


def test_last_calendar_days_asks_for_a_quarter_before_django() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(request.url.path)

    built = _assistant(handler, [_sma_call()])
    answer = asyncio.run(built.assistant.answer(_request("ACME last 20 days return and sma")))

    assert answer.status == "clarification_required"
    assert "2029-11-16" in answer.answer
    assert "2030-02-15" in answer.answer
    assert "shorter start and end" in answer.answer
    assert built.model.prompts == []


def test_named_dates_still_call_django() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["start"].startswith("2029-11-16")
        return httpx.Response(
            200,
            json={"success": True, "data": {"results": [{"sma": 10.0}]}},
        )

    call = SelectedToolCall(
        name="get_moving_average",
        arguments={
            "instrument_symbol": "ACME",
            "exchange_code": "XNYS",
            "indicator": "sma",
            "timeframe": "1d",
            "window": 20,
            "start": "2029-11-16T00:00:00Z",
            "end": "2030-02-15T00:00:00Z",
        },
    )
    built = _assistant(handler, [call], text="Django returned the quarter.")
    answer = asyncio.run(
        built.assistant.answer(_request("ACME XNYS SMA from 2029-11-16 to 2030-02-15"))
    )
    assert answer.status == "completed"
    assert "Django returned the quarter." in answer.answer


def test_prompt_uses_the_authenticated_callers_portfolio() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/v1/portfolios/"):
            assert request.headers["authorization"] == f"Bearer {_TOKEN}"
            assert "user_id" not in request.url.params
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "results": [
                            {
                                "id": "book-1",
                                "name": "Core book",
                                "instruments": [
                                    {
                                        "is_active": True,
                                        "instrument": {"symbol": "ACME"},
                                        "exchange": {"code": "XNYS"},
                                    }
                                ],
                            }
                        ]
                    },
                },
            )
        return httpx.Response(200, json={"success": True, "data": {"results": []}})

    client = DjangoClient("http://django.test/", transport=httpx.MockTransport(handler))
    pipeline = GuardrailPipeline(4000)
    model = _Model([_sma_call(exchange_code="XNYS")], "unused")
    assistant = AnalyticsAssistant(
        model,
        RateLimiter(10, 60),
        DjangoAnalyticsExecutor(client, AnalyticsToolCatalog(10), pipeline),
        AnalyticsReferenceLookup(None, pipeline),
        pipeline,
    )
    answer = asyncio.run(assistant.answer(_request("What is my 20-day SMA?")))

    assert "Core book: ACME on XNYS" in model.prompts[0]
    assert "book-1" not in model.prompts[0]
    assert _TOKEN not in model.prompts[0]
    assert "No 1d candle aggregation has been made for AAPL on XNYS" in answer.answer
    assert len(model.prompts) == 1


def test_drawdown_percent_is_quoted_from_django() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(
            ("/api/v1/portfolios/", "/api/v1/exchanges/", "/api/v1/instruments/")
        ):
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {"results": [{"id": "book-1", "name": "Core book"}]},
                },
            )
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": [
                    {
                        "maximum_drawdown": -0.172,
                        "instrument": {"symbol": "ACME"},
                        "exchange": {"code": "XNYS"},
                        "requested_range": {"start_date": "2029-01-01", "end_date": "2030-12-31"},
                        "results": [{"trading_date": "2030-04-04", "value": -0.01}],
                    }
                ],
            },
        )

    call = SelectedToolCall(
        name="get_drawdown",
        arguments={
            "portfolio_id": "Core book",
            "start_date": "2029-01-01",
            "end_date": "2030-12-31",
        },
    )
    client = DjangoClient("http://django.test/", transport=httpx.MockTransport(handler))
    pipeline = GuardrailPipeline(4000)
    model = _Model([call], "invented drawdown")
    assistant = AnalyticsAssistant(
        model,
        RateLimiter(10, 60),
        DjangoAnalyticsExecutor(client, AnalyticsToolCatalog(10), pipeline),
        AnalyticsReferenceLookup(None, pipeline),
        pipeline,
    )
    answer = asyncio.run(
        assistant.answer(_request("max drawdown percent of core book in 2029 to 2030"))
    )

    assert answer.status == "completed"
    assert "invented" not in answer.answer
    assert "-0.172" in answer.answer
    assert "-17.2%" in answer.answer
    assert "Core book ACME on XNYS" in answer.answer
    assert len(model.prompts) == 1


def test_empty_complete_candles_are_read_again_with_incomplete_bars() -> None:
    flags: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(
            ("/api/v1/portfolios/", "/api/v1/exchanges/", "/api/v1/instruments/")
        ):
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "results": [
                            {
                                "id": "book-1",
                                "name": "Core book",
                                "code": "XNYS",
                                "symbol": "ACME",
                            }
                        ]
                    },
                },
            )
        flags.append(request.url.params.get("include_incomplete", ""))
        if request.url.params.get("include_incomplete") != "true":
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": [{"data_availability": {"observation_count": 0}, "results": []}],
                },
            )
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": [
                    {
                        "parameters": {"include_incomplete": True},
                        "data_availability": {"observation_count": 1},
                        "results": [{"timestamp": "2030-04-04T00:00:00Z", "value": 112.38}],
                    }
                ],
            },
        )

    call = SelectedToolCall(
        name="get_moving_average",
        arguments={
            "portfolio_id": "book-1",
            "indicator": "sma",
            "timeframe": "1d",
            "window": 20,
            "start": "2029-01-01T00:00:00Z",
            "end": "2030-12-31T23:59:59Z",
        },
    )
    client = DjangoClient("http://django.test/", transport=httpx.MockTransport(handler))
    pipeline = GuardrailPipeline(4000)
    model = _Model([call], "SMA is 112.38 from incomplete candles.")
    assistant = AnalyticsAssistant(
        model,
        RateLimiter(10, 60),
        DjangoAnalyticsExecutor(client, AnalyticsToolCatalog(10), pipeline),
        AnalyticsReferenceLookup(None, pipeline),
        pipeline,
    )
    answer = asyncio.run(assistant.answer(_request("SMA of Core book in 2029 to 2030")))

    assert flags == ["", "true"]
    assert answer.status == "completed"
    assert "112.38" in model.prompts[-1]
    assert "SMA is 112.38 from incomplete candles." in answer.answer


def test_catalog_is_read_before_the_analytics_tool() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("/api/v1/portfolios/"):
            body = {
                "results": [
                    {
                        "id": "book-1",
                        "name": "Core book",
                        "instruments": [
                            {
                                "is_active": True,
                                "instrument": {
                                    "symbol": "ACME",
                                    "asset_class": "equity",
                                    "exchange": {"code": "XNYS"},
                                },
                                "exchange": {"code": "XNYS"},
                            }
                        ],
                    }
                ]
            }
        elif request.url.path.endswith("/api/v1/exchanges/"):
            body = {
                "results": [{"code": "XNYS", "name": "New York", "timezone": "America/New_York"}]
            }
        elif request.url.path.endswith("/api/v1/instruments/"):
            body = {
                "results": [
                    {
                        "symbol": "ACME",
                        "name": "Acme",
                        "asset_class": "equity",
                        "exchange": {"code": "XNYS"},
                    }
                ]
            }
        else:
            body = {"results": [{"results": [{"value": 1.5}]}]}
        return httpx.Response(200, json={"success": True, "data": body})

    call = SelectedToolCall(
        name="get_volatility_indicators",
        arguments={"portfolio_id": "Core book", "indicator": "atr", "timeframe": "1d"},
    )
    client = DjangoClient("http://django.test/", transport=httpx.MockTransport(handler))
    pipeline = GuardrailPipeline(4000)
    model = _Model([call], "ATR is 1.5.")
    assistant = AnalyticsAssistant(
        model,
        RateLimiter(10, 60),
        DjangoAnalyticsExecutor(client, AnalyticsToolCatalog(10), pipeline),
        AnalyticsReferenceLookup(None, pipeline),
        pipeline,
    )
    answer = asyncio.run(assistant.answer(_request("ATR for my portfolio")))

    assert answer.status == "completed"
    assert seen[:3] == [
        "/api/v1/portfolios/",
        "/api/v1/exchanges/",
        "/api/v1/instruments/",
    ]
    assert seen[3] == "/api/v1/analytics/atr/"
    assert "Core book: ACME on XNYS, equity" in model.prompts[0]
    assert "XNYS, New York, America/New_York" in model.prompts[0]
    assert "ACME, Acme, equity, XNYS" in model.prompts[0]
    assert "book-1" not in model.prompts[0]


def test_portfolio_name_is_sent_to_django_as_the_portfolio_id() -> None:
    portfolio_id = "8e5fef0f-d80d-49c3-8c15-4002cceded2b"
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(("/api/v1/exchanges/", "/api/v1/instruments/")):
            return httpx.Response(200, json={"success": True, "data": {"results": []}})
        if request.url.path.endswith("/api/v1/portfolios/"):
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "results": [
                            {
                                "id": portfolio_id,
                                "name": "Core book",
                                "instruments": [
                                    {
                                        "instrument": {"symbol": "ACME"},
                                        "exchange": {"code": "XNYS"},
                                        "is_active": True,
                                    }
                                ],
                            }
                        ]
                    },
                },
            )
        sent.append(request.url.params.get("portfolio_id", ""))
        return httpx.Response(
            200,
            json={"success": True, "data": {"results": [{"results": [{"value": 1.5}]}]}},
        )

    call = SelectedToolCall(
        name="get_volatility_indicators",
        arguments={"portfolio_id": "Core Book", "indicator": "atr", "timeframe": "1d"},
    )
    client = DjangoClient("http://django.test/", transport=httpx.MockTransport(handler))
    pipeline = GuardrailPipeline(4000)
    assistant = AnalyticsAssistant(
        _Model([call], "ATR is 1.5."),
        RateLimiter(10, 60),
        DjangoAnalyticsExecutor(client, AnalyticsToolCatalog(10), pipeline),
        AnalyticsReferenceLookup(None, pipeline),
        pipeline,
    )
    answer = asyncio.run(assistant.answer(_request("ATR for my portfolio")))

    assert answer.status == "completed"
    assert sent == [portfolio_id]


def test_explanation_uses_the_portfolio_name() -> None:
    portfolio_id = "8e5fef0f-d80d-49c3-8c15-4002cceded2b"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/v1/portfolios/"):
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "results": [{"id": portfolio_id, "name": "Core book", "instruments": []}]
                    },
                },
            )
        return httpx.Response(
            200,
            json={"success": True, "data": {"results": [{"stochastic": 1.0}]}},
        )

    call = SelectedToolCall(
        name="get_momentum_indicators",
        arguments={
            "portfolio_id": portfolio_id,
            "indicator": "stochastic",
            "timeframe": "1d",
            "window": 14,
        },
    )
    client = DjangoClient("http://django.test/", transport=httpx.MockTransport(handler))
    pipeline = GuardrailPipeline(4000)
    model = _Model([call], "Core book stochastic is taken from Django.")
    assistant = AnalyticsAssistant(
        model,
        RateLimiter(10, 60),
        DjangoAnalyticsExecutor(client, AnalyticsToolCatalog(10), pipeline),
        AnalyticsReferenceLookup(None, pipeline),
        pipeline,
    )
    answer = asyncio.run(assistant.answer(_request("Show the daily stochastic for my portfolio")))

    assert answer.data.portfolio_name == "Core book"
    assert portfolio_id not in model.prompts[-1]
    assert "Core book" in model.prompts[-1]


def test_analytics_selection_is_rate_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    del monkeypatch

    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Django analytics was called")

    client = DjangoClient("http://django.test/", transport=httpx.MockTransport(handler))
    pipeline = GuardrailPipeline(4000)
    assistant = AnalyticsAssistant(
        _Model([], "unused"),
        RateLimiter(0, 60),
        DjangoAnalyticsExecutor(client, AnalyticsToolCatalog(10), pipeline),
        AnalyticsReferenceLookup(None, pipeline),
        pipeline,
    )
    with pytest.raises(LocalRateLimitError):
        asyncio.run(assistant.answer(_request("What is SMA?")))


@dataclass
class _Built:
    assistant: AnalyticsAssistant
    model: _Model
    retriever: _Retriever


def _assistant(
    handler: Callable[[httpx.Request], httpx.Response],
    calls: list[SelectedToolCall],
    chunks: list[RetrievedChunk] | None = None,
    text: str = "The latest value is taken from Django.",
) -> _Built:
    client = DjangoClient(
        "http://django.test/", transport=httpx.MockTransport(_with_holdings(handler))
    )
    pipeline = GuardrailPipeline(4000)
    model = _Model(calls, text)
    retriever = _Retriever(chunks or [])
    assistant = AnalyticsAssistant(
        model,
        RateLimiter(10, 60),
        DjangoAnalyticsExecutor(client, AnalyticsToolCatalog(10), pipeline),
        AnalyticsReferenceLookup(retriever, pipeline),
        pipeline,
    )
    return _Built(assistant=assistant, model=model, retriever=retriever)


def _with_holdings(
    handler: Callable[[httpx.Request], httpx.Response],
) -> Callable[[httpx.Request], httpx.Response]:
    def wrapped(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(
            ("/api/v1/portfolios/", "/api/v1/exchanges/", "/api/v1/instruments/")
        ):
            return httpx.Response(200, json={"success": True, "data": {"count": 0, "results": []}})
        return handler(request)

    return wrapped
