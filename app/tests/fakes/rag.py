from collections.abc import Sequence

from app.retrieval.access import query_access_scopes
from app.retrieval.exceptions import IndexDimensionMismatch, PineconeUnavailable
from app.retrieval.schemas import (
    ChunkMetadata,
    EmbeddedChunk,
    ScoredChunk,
    SparseVector,
    StoredDocumentState,
    StoreQuery,
)


class FakeEmbedder:
    def __init__(self, dimensions: int = 8, fail: str = "") -> None:
        self.dimensions = dimensions
        self.fail = fail
        self.dense_calls = 0
        self.sparse_calls = 0

    async def embed_dense(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        del input_type
        self.dense_calls += 1
        if self.fail == "dense":
            raise PineconeUnavailable("Pinecone is unavailable")
        return [_dense(text, self.dimensions) for text in texts]

    async def embed_sparse(self, texts: Sequence[str], input_type: str) -> list[SparseVector]:
        del input_type
        self.sparse_calls += 1
        if self.fail == "sparse":
            raise PineconeUnavailable("Pinecone is unavailable")
        return [_sparse(text) for text in texts]


class FakeStore:
    def __init__(self, dimension: int = 8, fail: str = "") -> None:
        self.dimension = dimension
        self.fail = fail
        self.records: dict[str, EmbeddedChunk] = {}

    async def upsert_chunks(self, chunks: Sequence[EmbeddedChunk]) -> None:
        self._raise()
        for chunk in chunks:
            self.records[chunk.chunk.chunk_id] = chunk

    async def query_dense(self, vector: list[float], query: StoreQuery) -> list[ScoredChunk]:
        self._raise()
        scored = [
            ScoredChunk(
                chunk_id=item.chunk.chunk_id,
                score=_cosine(vector, list(item.dense)),
                metadata=item.chunk.metadata,
            )
            for item in self.records.values()
            if _allowed(item.chunk.metadata, query)
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[: query.top_k]

    async def query_sparse(self, sparse: SparseVector, query: StoreQuery) -> list[ScoredChunk]:
        self._raise()
        scored = [
            ScoredChunk(
                chunk_id=item.chunk.chunk_id,
                score=_sparse_dot(sparse, item.sparse),
                metadata=item.chunk.metadata,
            )
            for item in self.records.values()
            if _allowed(item.chunk.metadata, query)
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[: query.top_k]

    async def delete_document(self, document_id: str) -> None:
        self._raise()
        stale = [key for key, item in self.records.items() if item.chunk.document_id == document_id]
        for key in stale:
            del self.records[key]

    async def delete_ids(self, ids: Sequence[str]) -> None:
        for item in ids:
            self.records.pop(item, None)

    async def list_document_ids(self, document_id: str) -> list[str]:
        return [key for key, item in self.records.items() if item.chunk.document_id == document_id]

    async def stored_document_state(self, document_id: str) -> StoredDocumentState:
        for item in self.records.values():
            if item.chunk.document_id == document_id:
                metadata = item.chunk.metadata
                return StoredDocumentState(metadata.content_hash, metadata.access_scope)
        return StoredDocumentState()

    async def assert_dimension(self) -> None:
        if self.fail == "dimension":
            raise IndexDimensionMismatch(
                "Pinecone index dimension does not match the embedding model"
            )
        if self.fail == "unavailable":
            raise PineconeUnavailable("Pinecone is unavailable")

    def _raise(self) -> None:
        if self.fail == "unavailable":
            raise PineconeUnavailable("Pinecone is unavailable")


def _dense(text: str, dimensions: int) -> list[float]:
    values = [0.0] * dimensions
    for index, char in enumerate(text):
        slot = index % dimensions
        values[slot] += (ord(char) % 17) / 17
    return values


def _sparse(text: str) -> SparseVector:
    indices: list[int] = []
    values: list[float] = []
    for token in text.lower().split():
        index = abs(hash(token)) % 10_000
        if index not in indices:
            indices.append(index)
            values.append(1.0)
    return SparseVector(indices=tuple(indices), values=tuple(values))


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _sparse_dot(left: SparseVector, right: SparseVector) -> float:
    right_map = dict(zip(right.indices, right.values, strict=True))
    score = 0.0
    for index, value in zip(left.indices, left.values, strict=True):
        if index in right_map:
            score += value * right_map[index]
    return score


def _allowed(metadata: ChunkMetadata, query: StoreQuery) -> bool:
    type_ok = query.document_type in {"", metadata.document_type}
    id_ok = query.document_id in {"", metadata.document_id}
    path_ok = query.source_path in {"", metadata.source_path}
    scope_ok = metadata.access_scope in query_access_scopes(query.access_scope)
    return scope_ok and type_ok and id_ok and path_ok
