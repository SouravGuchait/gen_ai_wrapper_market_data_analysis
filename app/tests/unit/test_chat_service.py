import asyncio

import pytest
from pydantic import BaseModel

from app.ai.prompts.basic_chat import BASIC_CHAT
from app.ai.services.chat_service import ChatTurn, GroundedChat, run_chat, run_grounded_chat
from app.llm.exceptions import LocalRateLimitError
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMResponse, TokenUsage
from app.prompts.rag import GROUNDED_RAG
from app.prompts.registry import UNTRUSTED_USER_TEXT
from app.retrieval.schemas import ChunkMetadata, RetrievalRequest, RetrievedChunk
from app.retrieval.service import RagAnswerConfig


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
    assert BASIC_CHAT.version == "basic_chat_v2"


class _Retriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        del request
        return self.chunks


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        document_id="analytics-guide",
        chunk_id="atr",
        source="Analytics guide",
        section="ATR",
        content="ATR is a price computed from trade candles.",
        score=1.0,
        dense_rank=1,
        sparse_rank=1,
        fused_rank=1,
        metadata=ChunkMetadata(source_path="rag_docs/ANALYTICS_BUSINESS_LOGIC.md"),
    )


def test_chat_answers_from_retrieved_documents() -> None:
    provider = _Provider()
    limiter = RateLimiter(5, 60)
    grounded = GroundedChat(
        retriever=_Retriever([_chunk()]),
        config=RagAnswerConfig(
            generation=GenerationConfig(temperature=0.0, max_output_tokens=32, timeout_seconds=5.0),
            maximum_context_tokens=1000,
            encoding_name="cl100k_base",
        ),
        access_scope="approved",
    )
    answer = asyncio.run(
        run_grounded_chat(provider, limiter, _turn("What is ATR?", "21", None), grounded)
    )

    assert "ATR is a price computed from trade candles." in provider.user_message
    assert provider.system_message == GROUNDED_RAG.system_template
    assert answer.response.text.startswith("answer:")
    assert "rag_docs/" not in provider.user_message


def test_chat_uses_the_basic_prompt_when_retrieval_is_empty() -> None:
    provider = _Provider()
    grounded = GroundedChat(
        retriever=_Retriever([]),
        config=RagAnswerConfig(
            generation=GenerationConfig(temperature=0.0, max_output_tokens=32, timeout_seconds=5.0),
            maximum_context_tokens=1000,
            encoding_name="cl100k_base",
        ),
        access_scope="approved",
    )
    asyncio.run(
        run_grounded_chat(provider, RateLimiter(5, 60), _turn("Hello", "21", None), grounded)
    )

    assert provider.system_message == BASIC_CHAT.system_template
    assert provider.user_message == "Hello"


def test_chat_rate_limit_is_per_user() -> None:
    provider = _Provider()
    limiter = RateLimiter(1, 60)
    asyncio.run(run_chat(provider, limiter, _turn("one", "21", None)))
    with pytest.raises(LocalRateLimitError):
        asyncio.run(run_chat(provider, limiter, _turn("two", "21", None)))
    answer = asyncio.run(run_chat(provider, limiter, _turn("three", "22", None)))

    assert answer.response.text == "answer:three"
    assert provider.calls == 2
