from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPBearer
from langsmith import traceable

from app.ai.prompts.basic_chat import BASIC_CHAT
from app.api.dependencies import get_current_django_user, get_llm_provider, get_llm_rate_limiter
from app.core.config import get_settings
from app.core.request_id import read_request_id
from app.llm.model_config import generation_config
from app.llm.providers.openai_compatible import OpenAICompatibleProvider
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import LLMRequest
from app.prompts.registry import render_prompt
from app.schemas.django_user import DjangoAuthMe
from app.schemas.llm import LLMTestData, LLMTestEnvelope, LLMTestRequest
from app.security.pipeline import GuardrailPipeline
from app.services.llm_service import audit_user_id, run_llm_test

_bearer_scheme = HTTPBearer(auto_error=False)
router = APIRouter(
    prefix="/llm",
    tags=["llm"],
    dependencies=[Depends(_bearer_scheme)],
)


@router.post("/test", response_model=LLMTestEnvelope)
@traceable(name="llm_test", run_type="chain")
async def test_llm(
    payload: LLMTestRequest,
    request: Request,
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
    provider: Annotated[OpenAICompatibleProvider, Depends(get_llm_provider)],
    limiter: Annotated[RateLimiter, Depends(get_llm_rate_limiter)],
) -> LLMTestEnvelope:
    settings = get_settings()
    pipeline = GuardrailPipeline(settings.max_prompt_chars)
    request_id = read_request_id(request)
    user_id = audit_user_id(user)
    message = pipeline.screen_input(payload.message, request_id, user_id)
    rendered = render_prompt(BASIC_CHAT, {"message": message})
    result = await run_llm_test(
        provider,
        limiter,
        LLMRequest(
            message=rendered.user_message,
            system_message=rendered.system_message,
            config=generation_config(settings),
            request_id=request_id,
            user_id=user_id,
        ),
    )
    response_text = pipeline.screen_output(result.text, request_id, user_id)
    return LLMTestEnvelope(
        success=True,
        data=LLMTestData(
            response=response_text,
            provider=result.provider,
            model=result.model,
            finish_reason=result.finish_reason,
            usage=result.usage,
            request_id=result.request_id,
            duration_seconds=result.duration_seconds,
        ),
    )
