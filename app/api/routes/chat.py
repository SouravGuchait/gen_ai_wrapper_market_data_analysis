from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBearer
from pydantic import BaseModel

from app.ai.services.chat_service import (
    ChatAnswer,
    ChatTurn,
    GroundedChat,
    run_chat,
    run_grounded_chat,
)
from app.api.chat_stream import envelope, guarded_events
from app.api.dependencies import ChatBundle, get_chat_bundle
from app.core.config import Settings, get_settings
from app.core.request_id import read_request_id
from app.llm.model_config import generation_config
from app.retrieval.access import PUBLIC_SCOPE, STAFF_SCOPE
from app.retrieval.service import RagAnswerConfig
from app.schemas.analytics import AnalyticsAnswer, AnalyticsEnvelope
from app.schemas.assistant import ChatEnvelope, ChatRequest
from app.security.pipeline import GuardrailPipeline
from app.services.analytics_service import (
    AnalyticsAssistant,
    AnalyticsReferenceLookup,
    AnalyticsRequest,
)
from app.services.llm_service import audit_user_id
from app.services.question_kind import asks_for_figures
from app.tools.django_analytics import AnalyticsToolCatalog, DjangoAnalyticsExecutor

_bearer_scheme = HTTPBearer(auto_error=False)
router = APIRouter(
    prefix="/assistant",
    tags=["assistant"],
    dependencies=[Depends(_bearer_scheme)],
)


@router.post("/chat/", response_model=ChatEnvelope | AnalyticsEnvelope)
async def chat(
    payload: ChatRequest,
    request: Request,
    bundle: Annotated[ChatBundle, Depends(get_chat_bundle)],
) -> ChatEnvelope | AnalyticsEnvelope:
    settings = get_settings()
    if asks_for_figures(payload.message):
        return AnalyticsEnvelope(
            success=True,
            data=await figure_answer(payload, request, bundle, settings),
        )
    return envelope(await complete_chat(payload, request, bundle, settings))


@router.post("/chat/stream/")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    bundle: Annotated[ChatBundle, Depends(get_chat_bundle)],
) -> StreamingResponse:
    settings = get_settings()
    frames = guarded_events(
        _documentation_done(payload, request, bundle, settings),
        _DOC_THOUGHTS,
    )
    if asks_for_figures(payload.message):
        frames = guarded_events(
            _figures(payload, request, bundle, settings),
            _FIGURE_THOUGHTS,
        )
    return StreamingResponse(
        frames,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


_DOC_THOUGHTS = (
    "Checking the question against the safety rules.",
    "This is a documentation question, so the answer has to come from the approved guides.",
    "Searching those guides for the matching section.",
)
_FIGURE_THOUGHTS = (
    "Checking the question against the safety rules.",
    "This asks for a live series, so I will not invent the number.",
    "Calling Django analytics with your signed-in account.",
    "Reading the returned points and keeping warm-up gaps null.",
)


def _documentation_done(
    payload: ChatRequest,
    request: Request,
    bundle: ChatBundle,
    settings: Settings,
) -> Callable[[], Awaitable[tuple[str, BaseModel]]]:
    async def load() -> tuple[str, BaseModel]:
        answer = await complete_chat(payload, request, bundle, settings)
        return answer.response.text, envelope(answer)

    return load


def _figures(
    payload: ChatRequest,
    request: Request,
    bundle: ChatBundle,
    settings: Settings,
) -> Callable[[], Awaitable[tuple[str, BaseModel]]]:
    async def load() -> tuple[str, BaseModel]:
        result = await figure_answer(payload, request, bundle, settings)
        return result.answer, AnalyticsEnvelope(success=True, data=result)

    return load


async def complete_chat(
    payload: ChatRequest,
    request: Request,
    bundle: ChatBundle,
    settings: Settings,
) -> ChatAnswer:
    turn = _turn(payload, request, bundle, settings)
    if bundle.retriever is None:
        return await run_chat(bundle.provider, bundle.limiter, turn)
    return await _grounded(bundle, turn, settings)


async def figure_answer(
    payload: ChatRequest,
    request: Request,
    bundle: ChatBundle,
    settings: Settings,
) -> AnalyticsAnswer:
    pipeline = GuardrailPipeline(settings.max_prompt_chars)
    executor = DjangoAnalyticsExecutor(
        bundle.client,
        AnalyticsToolCatalog(settings.django_timeout_seconds),
        pipeline,
    )
    assistant = AnalyticsAssistant(
        bundle.provider,
        bundle.limiter,
        executor,
        AnalyticsReferenceLookup(bundle.retriever, pipeline),
        pipeline,
    )
    return await assistant.answer(
        AnalyticsRequest(
            message=payload.message,
            conversation_id=payload.conversation_id or "",
            config=generation_config(settings),
            request_id=read_request_id(request),
            user_id=audit_user_id(bundle.user),
            bearer_token=request.headers.get("authorization", "").split()[1],
        )
    )


def _turn(
    payload: ChatRequest,
    request: Request,
    bundle: ChatBundle,
    settings: Settings,
) -> ChatTurn:
    return ChatTurn(
        message=payload.message,
        conversation_id=payload.conversation_id,
        config=generation_config(settings),
        request_id=read_request_id(request),
        user_id=audit_user_id(bundle.user),
    )


async def _grounded(bundle: ChatBundle, turn: ChatTurn, settings: Settings) -> ChatAnswer:
    scope = STAFF_SCOPE if bundle.user.has_staff_access() else PUBLIC_SCOPE
    retriever = bundle.retriever
    if retriever is None:
        return await run_chat(bundle.provider, bundle.limiter, turn)
    return await run_grounded_chat(
        bundle.provider,
        bundle.limiter,
        turn,
        GroundedChat(
            retriever=retriever,
            config=RagAnswerConfig(
                generation=turn.config,
                maximum_context_tokens=settings.rag_maximum_context_tokens,
                encoding_name=settings.rag_token_encoding,
            ),
            access_scope=scope,
        ),
    )
