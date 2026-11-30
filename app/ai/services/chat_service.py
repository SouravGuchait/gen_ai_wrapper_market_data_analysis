from dataclasses import dataclass

from langsmith import traceable

from app.ai.prompts.basic_chat import BASIC_CHAT
from app.core.config import get_settings
from app.llm.base import LLMProvider
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMRequest, LLMResponse
from app.prompts.registry import render_prompt
from app.security.pipeline import GuardrailPipeline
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
    screened = pipeline.screen_output(result.text, turn.request_id, turn.user_id)
    return ChatAnswer(
        response=result.model_copy(update={"text": screened}),
        conversation_id=turn.conversation_id,
    )
