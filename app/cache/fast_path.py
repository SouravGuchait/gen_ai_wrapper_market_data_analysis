import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from langsmith import traceable

from app.ai.prompts.basic_chat import BASIC_CHAT
from app.ai.services.chat_service import ChatAnswer
from app.api.chat_stream import envelope
from app.cache.answers import AnswerCache, AnswerWrite, answer_key, text_answer
from app.cache.catalog import CuratedAnswers
from app.cache.classifier import (
    DOCUMENTATION,
    LIVE_ANALYTICS,
    MIXED,
    STABLE_FAQ,
    RequestClassifier,
)
from app.cache.conversation import ConversationState
from app.cache.keys import normalize_question
from app.cache.metrics import CacheMetrics
from app.cache.protocol import CacheStore
from app.core.config import Settings
from app.prompts.rag import GROUNDED_RAG
from app.schemas.analytics import AnalyticsAnswer, AnalyticsEnvelope
from app.schemas.assistant import ChatEnvelope

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnContext:
    message: str
    conversation_id: str
    request_id: str
    user_id: str
    access_scope: str
    provider: str
    model: str


@dataclass
class RouteHandlers:
    live: Callable[[], Awaitable[AnalyticsAnswer]]
    document: Callable[[], Awaitable[ChatAnswer]]
    faq_model: Callable[[], Awaitable[ChatAnswer]]
    workflow: Callable[[], Awaitable[ChatAnswer]]


def _redact_turn(inputs: dict[str, object]) -> dict[str, str]:
    turn = inputs.get("turn")
    if not isinstance(turn, TurnContext):
        return {"request": "redacted"}
    return {"request_id": turn.request_id, "user_id": turn.user_id}


class FastPath:
    """Authenticate first, then cache, classify, and only then call a model or the graph."""

    def __init__(self, store: CacheStore, metrics: CacheMetrics, settings: Settings) -> None:
        self._settings = settings
        self._metrics = metrics
        self._answers = AnswerCache(store, metrics)
        self._conversation = ConversationState(store, settings.cache_conversation_ttl_seconds)
        self._classifier = RequestClassifier()
        self._catalog = CuratedAnswers()

    @traceable(name="fast_path_route", run_type="chain", process_inputs=_redact_turn)
    async def respond(
        self,
        turn: TurnContext,
        handlers: RouteHandlers,
    ) -> ChatEnvelope | AnalyticsEnvelope:
        route = self._classifier.classify(turn.message)
        self._metrics.route(route)
        result = await self._run(route, turn, handlers)
        await self._conversation.remember(turn.user_id, turn.conversation_id, route)
        logger.info(
            "fast_path request_id=%s user_id=%s route=%s cache=%s",
            turn.request_id,
            turn.user_id,
            route,
            self._answers.outcome,
        )
        return result

    async def _run(
        self,
        route: str,
        turn: TurnContext,
        handlers: RouteHandlers,
    ) -> ChatEnvelope | AnalyticsEnvelope:
        result: ChatEnvelope | AnalyticsEnvelope
        if route == LIVE_ANALYTICS:
            self._answers.outcome = "bypass"
            result = AnalyticsEnvelope(success=True, data=await handlers.live())
        elif route == MIXED:
            self._answers.outcome = "workflow"
            result = envelope(await handlers.workflow())
        elif route == STABLE_FAQ:
            result = envelope(await self._faq(turn, handlers))
        elif route == DOCUMENTATION:
            result = envelope(await self._documentation(turn, handlers))
        else:
            self._answers.outcome = "bypass"
            result = envelope(await handlers.document())
        return result

    async def _faq(self, turn: TurnContext, handlers: RouteHandlers) -> ChatAnswer:
        key = self._exact_key(STABLE_FAQ, turn, BASIC_CHAT.version)
        cached = await self._answers.read(key, turn.access_scope, turn.user_id)
        if cached is not None:
            return _bind(cached, turn.conversation_id)
        curated = self._catalog.answer(normalize_question(turn.message))
        if curated != "":
            return await self._store_curated(key, turn, curated)
        answer = await self._answers.fill(
            key,
            turn.access_scope,
            turn.user_id,
            self._settings.cache_answer_ttl_seconds,
            handlers.faq_model,
        )
        return _bind(answer, turn.conversation_id)

    async def _documentation(self, turn: TurnContext, handlers: RouteHandlers) -> ChatAnswer:
        key = self._exact_key(DOCUMENTATION, turn, GROUNDED_RAG.version)
        answer = await self._answers.fill(
            key,
            turn.access_scope,
            turn.user_id,
            self._settings.cache_answer_ttl_seconds,
            handlers.document,
        )
        return _bind(answer, turn.conversation_id)

    async def _store_curated(self, key: str, turn: TurnContext, curated: str) -> ChatAnswer:
        answer = text_answer(curated, "curated", "catalog", turn.conversation_id, turn.request_id)
        await self._answers.write(
            AnswerWrite(
                key,
                answer,
                turn.access_scope,
                "",
                self._settings.cache_answer_ttl_seconds,
                0,
            )
        )
        return answer

    def _exact_key(self, kind: str, turn: TurnContext, prompt_version: str) -> str:
        version = prompt_version
        if self._settings.cache_prompt_version != "":
            version = self._settings.cache_prompt_version
        return answer_key(
            {
                "kind": kind,
                "question": normalize_question(turn.message),
                "scope": turn.access_scope,
                "user_id": "",
                "prompt_version": version,
                "provider": turn.provider,
                "model": turn.model,
                "knowledge_version": self._settings.cache_knowledge_version,
            }
        )


def _bind(answer: ChatAnswer, conversation_id: str) -> ChatAnswer:
    if conversation_id == "":
        return answer
    return ChatAnswer(response=answer.response, conversation_id=conversation_id)
