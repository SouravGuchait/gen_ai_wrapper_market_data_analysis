import asyncio

import pytest
from pydantic import BaseModel

from app.ai.prompts.basic_chat import BASIC_CHAT
from app.ai.services.chat_service import ChatTurn, run_chat
from app.llm.exceptions import LocalRateLimitError
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMResponse, TokenUsage
from app.prompts.registry import UNTRUSTED_USER_TEXT


class _Provider:
    def __init__(self) -> None:
        self.provider_name = "xai"
        self.model_id = "configured-model"
        self.user_message = ""
        self.system_message = ""
        self.calls = 0

    async def generate(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
    ) -> LLMResponse:
        del config
        self.calls += 1
        self.system_message = system_message
        self.user_message = user_message
        return LLMResponse(
            text=f"answer:{user_message}",
            provider=self.provider_name,
            model=self.model_id,
            finish_reason="stop",
            usage=TokenUsage(input_tokens=1, output_tokens=2, total_tokens=3),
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
        raise RuntimeError("structured output is not used by this test")

    async def aclose(self) -> None:
        return None


def _turn(message: str, user_id: str, conversation_id: str | None) -> ChatTurn:
    return ChatTurn(
        message=message,
        conversation_id=conversation_id,
        config=GenerationConfig(temperature=0.0, max_output_tokens=32, timeout_seconds=5.0),
        request_id=f"request-{user_id}",
        user_id=user_id,
    )


def test_chat_uses_the_versioned_prompt_and_does_not_store_history() -> None:
    provider = _Provider()
    limiter = RateLimiter(5, 60)
    first = asyncio.run(run_chat(provider, limiter, _turn("What is RSI?", "21", None)))
    second = asyncio.run(
        run_chat(provider, limiter, _turn("What is drawdown?", "22", "same-conversation"))
    )

    assert first.conversation_id is None
    assert second.conversation_id == "same-conversation"
    assert first.response.text == "answer:What is RSI?"
    assert second.response.text == "answer:What is drawdown?"
    assert provider.user_message == "What is drawdown?"
    assert provider.system_message == BASIC_CHAT.system_template
    assert UNTRUSTED_USER_TEXT in provider.system_message
    assert "What is RSI?" not in provider.system_message
    assert BASIC_CHAT.version == "basic_chat_v1"


def test_chat_rate_limit_is_per_user() -> None:
    provider = _Provider()
    limiter = RateLimiter(1, 60)
    asyncio.run(run_chat(provider, limiter, _turn("one", "21", None)))
    with pytest.raises(LocalRateLimitError):
        asyncio.run(run_chat(provider, limiter, _turn("two", "21", None)))
    answer = asyncio.run(run_chat(provider, limiter, _turn("three", "22", None)))

    assert answer.response.text == "answer:three"
    assert provider.calls == 2
