import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import tiktoken
from langsmith import traceable

from app.llm.base import LLMProvider
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMRequest
from app.prompts.rag import GROUNDED_RAG
from app.prompts.registry import render_prompt
from app.retrieval.guardrail import RagDisclosureGuardrail
from app.retrieval.schemas import RagAnswer, RetrievalRequest, RetrievedChunk
from app.security.context_guard import ContextGuardrail
from app.services.llm_service import run_llm

logger = logging.getLogger(__name__)
_NO_MATCH = "No approved documents matched this question."


@dataclass(frozen=True)
class RagAnswerConfig:
    generation: GenerationConfig
    maximum_context_tokens: int
    encoding_name: str


class ChunkRetriever(Protocol):
    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]: ...


class RagAnswerService:
    def __init__(
        self,
        retriever: ChunkRetriever,
        provider: LLMProvider,
        limiter: RateLimiter,
        config: RagAnswerConfig,
    ) -> None:
        self._retriever = retriever
        self._provider = provider
        self._limiter = limiter
        self._config = config
        self._encoding = tiktoken.get_encoding(config.encoding_name)
        self._guardrail = RagDisclosureGuardrail()

    @traceable(name="rag_grounded_answer", run_type="chain")
    async def answer(self, request: RetrievalRequest) -> RagAnswer:
        self._guardrail.inspect_query(request.query, request.request_id, request.user_id)
        chunks = await self._retriever.retrieve(request)
        packed = pack_chunks(chunks, self._encoding, self._config.maximum_context_tokens)
        selected = list(self._guardrail.sanitize_chunks(packed))
        if len(selected) == 0:
            logger.info(
                "rag_empty request_id=%s user_id=%s",
                request.request_id,
                request.user_id,
            )
            return RagAnswer(text=_NO_MATCH, sources=(), chunks=())
        rendered = render_prompt(
            GROUNDED_RAG,
            {"message": request.query, "context": format_context(selected)},
        )
        result = await run_llm(
            self._provider,
            self._limiter,
            LLMRequest(
                message=rendered.user_message,
                system_message=rendered.system_message,
                config=self._config.generation,
                request_id=request.request_id,
                user_id=request.user_id,
            ),
        )
        usage = result.usage
        sources = unique_sources(selected)
        logger.info(
            "rag_answered request_id=%s user_id=%s provider=%s model=%s "
            "chunks=%d sources=%d input_tokens=%d output_tokens=%d",
            request.request_id,
            request.user_id,
            result.provider,
            result.model,
            len(selected),
            len(sources),
            usage.input_tokens,
            usage.output_tokens,
        )
        safe_text = self._guardrail.screen_model_output(
            result.text,
            request.request_id,
            request.user_id,
        )
        return RagAnswer(
            text=safe_text,
            sources=sources,
            chunks=tuple(selected),
            provider=result.provider,
            model=result.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
        )


def pack_chunks(
    chunks: Sequence[RetrievedChunk],
    encoding: tiktoken.Encoding,
    token_limit: int,
) -> list[RetrievedChunk]:
    selected: list[RetrievedChunk] = []
    used = 0
    for chunk in chunks:
        tokens = len(encoding.encode(chunk.content))
        if used + tokens > token_limit and len(selected) > 0:
            break
        selected.append(chunk)
        used += tokens
    return selected


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    guard = ContextGuardrail()
    blocks = [
        f"source={chunk.source} section={chunk.section}\n{guard.sandbox(chunk.content).text}"
        for chunk in chunks
    ]
    return "\n\n".join(blocks)


def unique_sources(chunks: Sequence[RetrievedChunk]) -> tuple[str, ...]:
    seen: list[str] = []
    for chunk in chunks:
        if chunk.source != "" and chunk.source not in seen:
            seen.append(chunk.source)
    return tuple(seen)
