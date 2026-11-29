from dataclasses import dataclass

from app.ai.prompts.basic_chat import BASIC_CHAT
from app.llm.base import LLMProvider
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMRequest, LLMResponse
from app.prompts.registry import render_prompt
from app.services.llm_service import run_llm_test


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


async def run_chat(
    provider: LLMProvider,
    limiter: RateLimiter,
    turn: ChatTurn,
) -> ChatAnswer:
    """Answer one message. There is no stored conversation history."""
    rendered = render_prompt(BASIC_CHAT, {"message": turn.message})
    result = await run_llm_test(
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
    return ChatAnswer(response=result, conversation_id=turn.conversation_id)
