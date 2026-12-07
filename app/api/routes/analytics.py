from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPBearer

from app.api.dependencies import AnalyticsBundle, get_analytics_bundle
from app.cache.analytics_cache import build_executor
from app.cache.factory import load_cache
from app.core.config import Settings, get_settings
from app.core.request_id import read_request_id
from app.llm.model_config import generation_config
from app.mcp.factory import open_mysql_fallback
from app.schemas.analytics import AnalyticsEnvelope
from app.schemas.assistant import ChatRequest
from app.security.pipeline import GuardrailPipeline
from app.services.analytics_service import (
    AnalyticsAssistant,
    AnalyticsReferenceLookup,
    AnalyticsRequest,
)
from app.services.llm_service import audit_user_id

_bearer_scheme = HTTPBearer(auto_error=False)
router = APIRouter(
    prefix="/assistant",
    tags=["assistant"],
    dependencies=[Depends(_bearer_scheme)],
)


@router.post("/analytics/", response_model=AnalyticsEnvelope)
async def analytics_question(
    payload: ChatRequest,
    request: Request,
    bundle: Annotated[AnalyticsBundle, Depends(get_analytics_bundle)],
) -> AnalyticsEnvelope:
    settings = get_settings()
    answer = await _assistant(bundle, settings, request).answer(
        AnalyticsRequest(
            message=payload.message,
            conversation_id=payload.conversation_id or "",
            config=generation_config(settings),
            request_id=read_request_id(request),
            user_id=audit_user_id(bundle.user),
            bearer_token=_bearer_token(request),
        )
    )
    return AnalyticsEnvelope(success=True, data=answer)


def _assistant(bundle: AnalyticsBundle, settings: Settings, request: Request) -> AnalyticsAssistant:
    pipeline = GuardrailPipeline(settings.max_prompt_chars)
    store, metrics = load_cache(request)
    executor = build_executor(bundle.client, settings, pipeline, store, metrics)
    assistant = AnalyticsAssistant(
        bundle.provider,
        bundle.limiter,
        executor,
        AnalyticsReferenceLookup(bundle.retriever, pipeline),
        pipeline,
    )
    assistant.mysql_fallback = open_mysql_fallback(request)
    return assistant


def _bearer_token(request: Request) -> str:
    return request.headers.get("authorization", "").split()[1]
