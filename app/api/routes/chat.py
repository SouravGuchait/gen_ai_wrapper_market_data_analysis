from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPBearer

from app.ai.services.chat_service import ChatTurn, run_chat
from app.api.dependencies import get_current_django_user, get_llm_provider, get_llm_rate_limiter
from app.core.config import get_settings
from app.core.request_id import read_request_id
from app.llm.model_config import generation_config
from app.llm.providers.openai_compatible import OpenAICompatibleProvider
from app.llm.rate_limit import RateLimiter
from app.schemas.assistant import ChatData, ChatEnvelope, ChatRequest
from app.schemas.django_user import DjangoAuthMe
from app.services.llm_service import audit_user_id

_bearer_scheme = HTTPBearer(auto_error=False)
router = APIRouter(
    prefix="/assistant",
    tags=["assistant"],
    dependencies=[Depends(_bearer_scheme)],
)


@router.post("/chat/", response_model=ChatEnvelope)
async def chat(
    payload: ChatRequest,
    request: Request,
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
    provider: Annotated[OpenAICompatibleProvider, Depends(get_llm_provider)],
    limiter: Annotated[RateLimiter, Depends(get_llm_rate_limiter)],
) -> ChatEnvelope:
    answer = await run_chat(
        provider,
        limiter,
        ChatTurn(
            message=payload.message,
            conversation_id=payload.conversation_id,
            config=generation_config(get_settings()),
            request_id=read_request_id(request),
            user_id=audit_user_id(user),
        ),
    )
    usage = answer.response.usage
    return ChatEnvelope(
        success=True,
        data=ChatData(
            conversation_id=answer.conversation_id,
            response=answer.response.text,
            provider=answer.response.provider,
            model=answer.response.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
        ),
    )
