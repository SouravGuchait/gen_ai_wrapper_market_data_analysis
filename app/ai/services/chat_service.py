import logging
from dataclasses import dataclass

from langsmith import traceable

from app.ai.prompts.basic_chat import BASIC_CHAT
from app.core.config import get_settings
from app.llm.base import LLMProvider
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMRequest, LLMResponse, TokenUsage
from app.prompts.registry import render_prompt
from app.retrieval.exceptions import RetrievalError
from app.retrieval.schemas import RetrievalRequest
from app.retrieval.service import ChunkRetriever, RagAnswerConfig, RagAnswerService
from app.security.pipeline import GuardrailPipeline
from app.services.llm_service import run_llm

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatTurn:
    message: str
    conversation_id: str | None
    config: GenerationConfig
    request_id: str
    user_id: str


@dataclass(frozen=True)
class ChatAnswer:
    response: LLMResponse
    conversation_id: str | None


@dataclass(frozen=True)
class GroundedChat:
    retriever: ChunkRetriever
    config: RagAnswerConfig
    access_scope: str


@traceable(name="assistant_chat", run_type="chain")
async def run_chat(
    provider: LLMProvider,
    limiter: RateLimiter,
    turn: ChatTurn,
) -> ChatAnswer:
    """Answer one message. There is no stored conversation history."""
    pipeline = GuardrailPipeline(get_settings().max_prompt_chars)
    message = pipeline.screen_input(turn.message, turn.request_id, turn.user_id)
    rendered = render_prompt(BASIC_CHAT, {"message": message})
    result = await run_llm(
        provider,
        limiter,
        LLMRequest(
            message=rendered.user_message,
            system_message=rendered.system_message,
            config=turn.config,
            request_id=turn.request_id,
            user_id=turn.user_id,
        ),
    )
    screened = pipeline.screen_output(result.text, turn.request_id, turn.user_id)
    return ChatAnswer(
        response=result.model_copy(update={"text": screened}),
        conversation_id=turn.conversation_id,
    )


@traceable(name="assistant_chat_rag", run_type="chain")
async def run_grounded_chat(
    provider: LLMProvider,
    limiter: RateLimiter,
    turn: ChatTurn,
    grounded: GroundedChat,
) -> ChatAnswer:
    """Retrieve approved documents, then answer. Fall back when nothing matches."""
    pipeline = GuardrailPipeline(get_settings().max_prompt_chars)
    message = pipeline.screen_input(turn.message, turn.request_id, turn.user_id)
    screened = ChatTurn(
        message=message,
        conversation_id=turn.conversation_id,
        config=turn.config,
        request_id=turn.request_id,
        user_id=turn.user_id,
    )
    service = RagAnswerService(grounded.retriever, provider, limiter, grounded.config)
    try:
        answer = await service.answer(
            RetrievalRequest(
                query=screened.message,
                access_scope=grounded.access_scope,
                request_id=screened.request_id,
                user_id=screened.user_id,
            )
        )
    except RetrievalError:
        logger.info(
            "chat_retrieval_unavailable request_id=%s user_id=%s",
            screened.request_id,
            screened.user_id,
        )
        return await run_chat(provider, limiter, screened)
    if len(answer.chunks) == 0:
        return await run_chat(provider, limiter, screened)
    usage = TokenUsage(
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
        total_tokens=answer.total_tokens,
    )
    return ChatAnswer(
        response=LLMResponse(
            text=answer.text,
            provider=answer.provider,
            model=answer.model,
            finish_reason="stop",
            usage=usage,
            request_id=turn.request_id,
            duration_seconds=0,
        ),
        conversation_id=turn.conversation_id,
    )
