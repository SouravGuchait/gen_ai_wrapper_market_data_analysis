import time
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError
from redis.exceptions import RedisError

from app.cache.keys import cache_key
from app.cache.metrics import CacheMetrics
from app.cache.protocol import CacheStore
from app.retrieval.access import PUBLIC_SCOPE, STAFF_SCOPE
from app.retrieval.schemas import ChunkMetadata, RetrievalRequest, RetrievedChunk
from app.retrieval.service import ChunkRetriever


class StoredChunk(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    document_id: str
    chunk_id: str
    source: str
    section: str
    content: str
    score: float
    dense_rank: int
    sparse_rank: int
    fused_rank: int
    metadata: ChunkMetadata
    access_scope: str = ""


class StoredRetrieval(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    scope: str
    stored_at: float
    chunks: list[StoredChunk]


class RetrievalIdentity(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    embedding_model_id: str
    sparse_model_id: str
    index_name: str
    namespace: str
    knowledge_version: str
    dense_top_k: int
    sparse_top_k: int
    final_top_k: int
    rrf_k: int


class CachingRetriever:
    """Repeat a Pinecone query from Redis when the scope and index version still match."""

    def __init__(
        self,
        inner: ChunkRetriever,
        store: CacheStore,
        identity: RetrievalIdentity,
        ttl_seconds: int,
        metrics: CacheMetrics,
    ) -> None:
        self._inner = inner
        self._store = store
        self._identity = identity
        self._ttl_seconds = ttl_seconds
        self._metrics = metrics

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        key = retrieval_key(request, self._identity)
        cached = await self._read(key, request.access_scope)
        if cached is not None:
            return cached
        return await self._miss(key, request)

    async def _miss(self, key: str, request: RetrievalRequest) -> list[RetrievedChunk]:
        async with self._store.flight(key):
            cached = await self._read(key, request.access_scope)
            if cached is not None:
                return cached
            chunks = await self._inner.retrieve(request)
            await self._write(key, request.access_scope, chunks)
            return chunks

    async def _read(self, key: str, scope: str) -> list[RetrievedChunk] | None:
        raw = await self._load(key)
        if raw == "":
            return None
        stored = _parse_retrieval(raw)
        if stored is None or stored.scope != scope or _leaks(stored, scope):
            self._metrics.blocked += 1
            await self._store.delete(key)
            return None
        return [_chunk(item) for item in stored.chunks]

    async def _write(self, key: str, scope: str, chunks: list[RetrievedChunk]) -> None:
        stored = StoredRetrieval(
            scope=scope,
            stored_at=time.time(),
            chunks=[_stored_chunk(chunk, scope) for chunk in chunks],
        )
        try:
            await self._store.set(key, stored.model_dump_json(), self._ttl_seconds)
        except (TimeoutError, OSError, RedisError):
            return

    async def _load(self, key: str) -> str:
        try:
            return await self._store.get(key)
        except (TimeoutError, OSError, RedisError):
            return ""


def retrieval_key(request: RetrievalRequest, identity: RetrievalIdentity) -> str:
    return cache_key(
        "retrieval",
        {
            "query": " ".join(request.query.lower().split()),
            "scope": request.access_scope,
            "document_type": request.document_type,
            "document_id": request.document_id,
            "source_path": request.source_path,
            "embedding_model": identity.embedding_model_id,
            "sparse_model": identity.sparse_model_id,
            "index": identity.index_name,
            "namespace": identity.namespace,
            "knowledge_version": identity.knowledge_version,
            "dense_top_k": str(identity.dense_top_k),
            "sparse_top_k": str(identity.sparse_top_k),
            "final_top_k": str(identity.final_top_k),
            "rrf_k": str(identity.rrf_k),
        },
    )


def _parse_retrieval(raw: str) -> StoredRetrieval | None:
    try:
        return StoredRetrieval.model_validate_json(raw)
    except ValidationError:
        return None


def _leaks(stored: StoredRetrieval, scope: str) -> bool:
    if scope != PUBLIC_SCOPE:
        return False
    return any(chunk.access_scope == STAFF_SCOPE for chunk in stored.chunks)


def _stored_chunk(chunk: RetrievedChunk, scope: str) -> StoredChunk:
    access_scope = chunk.metadata.access_scope or scope
    return StoredChunk(
        document_id=chunk.document_id,
        chunk_id=chunk.chunk_id,
        source=chunk.source,
        section=chunk.section,
        content=chunk.content,
        score=chunk.score,
        dense_rank=chunk.dense_rank,
        sparse_rank=chunk.sparse_rank,
        fused_rank=chunk.fused_rank,
        metadata=chunk.metadata,
        access_scope=access_scope,
    )


def _chunk(item: StoredChunk) -> RetrievedChunk:
    return RetrievedChunk(
        document_id=item.document_id,
        chunk_id=item.chunk_id,
        source=item.source,
        section=item.section,
        content=item.content,
        score=item.score,
        dense_rank=item.dense_rank,
        sparse_rank=item.sparse_rank,
        fused_rank=item.fused_rank,
        metadata=item.metadata,
    )
