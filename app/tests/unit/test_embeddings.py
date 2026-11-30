import asyncio

import pytest

from app.retrieval.embeddings import (
    EmbeddingConfig,
    PineconeEmbeddingClient,
    parse_dense_embeddings,
    parse_sparse_embeddings,
)
from app.retrieval.exceptions import EmbeddingDimensionMismatch, EmbeddingError, PineconeUnavailable


class _Inference:
    def __init__(self, payload: object, error: Exception | None = None) -> None:
        self.payload = payload
        self.error = error
        self.model = ""
        self.inputs: list[str] = []

    async def embed(
        self,
        model: str,
        inputs: list[str],
        parameters: dict[str, str | int],
    ) -> object:
        del parameters
        self.model = model
        self.inputs = inputs
        if self.error is not None:
            raise self.error
        return self.payload


def _config() -> EmbeddingConfig:
    return EmbeddingConfig(
        provider="pinecone",
        model_id="llama-text-embed-v2",
        sparse_model_id="pinecone-sparse-english-v0",
        dimensions=4,
        batch_size=2,
        timeout_seconds=5.0,
    )


def test_parse_dense_embeddings_rejects_dimension_mismatch() -> None:
    with pytest.raises(EmbeddingDimensionMismatch):
        parse_dense_embeddings([{"values": [0.1, 0.2]}], 4)


def test_parse_sparse_embeddings_requires_aligned_indices() -> None:
    with pytest.raises(EmbeddingError):
        parse_sparse_embeddings([{"sparse_indices": [1], "sparse_values": [0.2, 0.3]}])


def test_embedding_client_batches_and_maps_failures() -> None:
    inference = _Inference([{"values": [0.1, 0.2, 0.3, 0.4]}, {"values": [0.4, 0.3, 0.2, 0.1]}])
    client = PineconeEmbeddingClient(inference, _config())
    vectors = asyncio.run(client.embed_dense(["one", "two"], "passage"))

    assert len(vectors) == 2
    assert inference.model == "llama-text-embed-v2"

    failing = PineconeEmbeddingClient(_Inference([], error=RuntimeError("boom")), _config())
    with pytest.raises(PineconeUnavailable):
        asyncio.run(failing.embed_dense(["one"], "query"))
