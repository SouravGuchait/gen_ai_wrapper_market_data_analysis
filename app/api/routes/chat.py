from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPBearer

from app.ai.services.chat_service import ChatTurn, GroundedChat, run_chat, run_grounded_chat
from app.api.dependencies import ChatBundle, get_chat_bundle
from app.core.config import get_settings
from app.core.request_id import read_request_id
from app.llm.model_config import generation_config
from app.retrieval.access import PUBLIC_SCOPE, STAFF_SCOPE
from app.retrieval.service import RagAnswerConfig
from app.schemas.assistant import ChatData, ChatEnvelope, ChatRequest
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
    bundle: Annotated[ChatBundle, Depends(get_chat_bundle)],
) -> ChatEnvelope:
    settings = get_settings()
    turn = ChatTurn(
        message=payload.message,
        conversation_id=payload.conversation_id,
        config=generation_config(settings),
        request_id=read_request_id(request),
        user_id=audit_user_id(bundle.user),
    )
    if bundle.retriever is None:
        answer = await run_chat(bundle.provider, bundle.limiter, turn)
    else:
        scope = STAFF_SCOPE if bundle.user.has_staff_access() else PUBLIC_SCOPE
        answer = await run_grounded_chat(
            bundle.provider,
            bundle.limiter,
            turn,
            GroundedChat(
                retriever=bundle.retriever,
                config=RagAnswerConfig(
                    generation=turn.config,
                    maximum_context_tokens=settings.rag_maximum_context_tokens,
                    encoding_name=settings.rag_token_encoding,
                ),
                access_scope=scope,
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
