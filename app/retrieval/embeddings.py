import asyncio
from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.exceptions import (
    EmbeddingDimensionMismatch,
    EmbeddingError,
    PineconeAuthenticationError,
    PineconeUnavailable,
)
from app.retrieval.schemas import EmbeddingConfig, SparseVector

PASSAGE_INPUT = "passage"
QUERY_INPUT = "query"


class InferencePort(Protocol):
    async def embed(
        self,
        model: str,
        inputs: list[str],
        parameters: dict[str, str | int],
    ) -> object: ...


class DenseEmbeddingPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    values: list[float] = Field(default_factory=list)


class SparseEmbeddingPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    sparse_indices: list[int] = Field(default_factory=list)
    sparse_values: list[float] = Field(default_factory=list)


class EmbeddingClient(Protocol):
    async def embed_dense(self, texts: Sequence[str], input_type: str) -> list[list[float]]: ...

    async def embed_sparse(self, texts: Sequence[str], input_type: str) -> list[SparseVector]: ...


class PineconeEmbeddingClient:
    def __init__(self, inference: InferencePort, config: EmbeddingConfig) -> None:
        self._inference: InferencePort = inference
        self._config: EmbeddingConfig = config

    async def embed_dense(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in _batches(texts, self._config.batch_size):
            payload = await self._call(
                self._config.model_id,
                batch,
                {
                    "input_type": input_type,
                    "truncate": "END",
                    "dimension": self._config.dimensions,
                },
            )
            vectors.extend(parse_dense_embeddings(payload, self._config.dimensions))
        return vectors

    async def embed_sparse(self, texts: Sequence[str], input_type: str) -> list[SparseVector]:
        vectors: list[SparseVector] = []
        for batch in _batches(texts, self._config.batch_size):
            payload = await self._call(
                self._config.sparse_model_id,
                batch,
                {"input_type": input_type, "truncate": "END"},
            )
            vectors.extend(parse_sparse_embeddings(payload))
        return vectors

    async def _call(
        self,
        model: str,
        batch: list[str],
        parameters: dict[str, str | int],
    ) -> object:
        try:
            return await asyncio.wait_for(
                self._inference.embed(model, batch, parameters),
                timeout=self._config.timeout_seconds,
            )
        except TimeoutError as exc:
            raise PineconeUnavailable("Pinecone embedding request timed out") from exc
        except Exception as exc:
            raise _map_pinecone_error(exc) from None


def parse_dense_embeddings(payload: object, dimensions: int) -> list[list[float]]:
    rows = [
        DenseEmbeddingPayload.model_validate(item, from_attributes=True)
        for item in _embedding_rows(payload)
    ]
    if len(rows) == 0:
        raise EmbeddingError("Embedding provider returned an invalid response")
    vectors = [row.values for row in rows]
    for vector in vectors:
        if len(vector) != dimensions:
            raise EmbeddingDimensionMismatch(
                "Embedding dimension does not match the configured index"
            )
    return vectors


def parse_sparse_embeddings(payload: object) -> list[SparseVector]:
    rows = [
        SparseEmbeddingPayload.model_validate(item, from_attributes=True)
        for item in _embedding_rows(payload)
    ]
    if len(rows) == 0:
        raise EmbeddingError("Embedding provider returned an invalid response")
    parsed: list[SparseVector] = []
    for row in rows:
        if len(row.sparse_indices) != len(row.sparse_values):
            raise EmbeddingError("Embedding provider returned an invalid response")
        parsed.append(
            SparseVector(indices=tuple(row.sparse_indices), values=tuple(row.sparse_values))
        )
    return parsed


def _embedding_rows(payload: object) -> list[object]:
    if isinstance(payload, list):
        return payload
    data_attr = getattr(payload, "data", [])
    if isinstance(data_attr, list):
        return data_attr
    return []


def _batches(texts: Sequence[str], size: int) -> list[list[str]]:
    return [list(texts[start : start + size]) for start in range(0, len(texts), size)]


def _map_pinecone_error(exc: Exception) -> Exception:
    name = type(exc).__name__
    if name in {"UnauthorizedException", "ForbiddenException"}:
        return PineconeAuthenticationError("Pinecone rejected the credentials")
    if isinstance(exc, EmbeddingError | EmbeddingDimensionMismatch | PineconeUnavailable):
        return exc
    return PineconeUnavailable("Pinecone is unavailable")
