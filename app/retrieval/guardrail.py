from collections.abc import Sequence

from app.core.config import get_settings
from app.retrieval.exceptions import DisclosureBlocked
from app.retrieval.schemas import RetrievedChunk
from app.security.exceptions import GuardrailBlocked
from app.security.pipeline import GuardrailPipeline

_BLOCK_MESSAGE = "This assistant cannot disclose source code or credentials."


class RagDisclosureGuardrail:
    def __init__(self) -> None:
        self._pipeline = GuardrailPipeline(get_settings().max_prompt_chars)

    def inspect_query(self, query: str, request_id: str = "", user_id: str = "") -> None:
        try:
            self._pipeline.screen_input(query, request_id, user_id)
        except GuardrailBlocked:
            raise DisclosureBlocked(_BLOCK_MESSAGE) from None

    def public_source(self, source_path: str) -> str:
        return self._pipeline.public_source(source_path)

    def sanitize_text(self, text: str) -> str:
        return self._pipeline.redact_output(text)

    def screen_model_output(self, text: str, request_id: str, user_id: str) -> str:
        try:
            return self._pipeline.screen_output(text, request_id, user_id)
        except GuardrailBlocked:
            raise DisclosureBlocked(_BLOCK_MESSAGE) from None

    def sanitize_chunks(self, chunks: Sequence[RetrievedChunk]) -> tuple[RetrievedChunk, ...]:
        return tuple(self._public_chunk(chunk) for chunk in chunks)

    def _public_chunk(self, chunk: RetrievedChunk) -> RetrievedChunk:
        content = self.sanitize_text(chunk.content)
        heading = self.sanitize_text(chunk.metadata.heading_path)
        metadata = chunk.metadata.model_copy(
            update={"source_path": "", "content": content, "heading_path": heading}
        )
        return RetrievedChunk(
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            source=self.public_source(chunk.source),
            section=self.sanitize_text(chunk.section),
            content=content,
            score=chunk.score,
            dense_rank=chunk.dense_rank,
            sparse_rank=chunk.sparse_rank,
            fused_rank=chunk.fused_rank,
            metadata=metadata,
        )
