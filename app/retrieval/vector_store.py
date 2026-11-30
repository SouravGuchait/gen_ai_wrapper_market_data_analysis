from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.retrieval.access import query_access_scopes
from app.retrieval.exceptions import (
    IndexDimensionMismatch,
    PineconeAuthenticationError,
    PineconeUnavailable,
)
from app.retrieval.schemas import (
    ChunkMetadata,
    EmbeddedChunk,
    ScoredChunk,
    SparseVector,
    StoredDocumentState,
    StoreQuery,
)


class SparseValuesDict(TypedDict):
    indices: list[int]
    values: list[float]


class VectorRecord(TypedDict, total=False):
    id: str
    values: list[float]
    sparse_values: SparseValuesDict
    metadata: dict[str, str]


@dataclass(frozen=True)
class IndexQuery:
    top_k: int
    namespace: str
    vector: list[float] | None = None
    sparse_vector: SparseValuesDict | None = None
    metadata_filter: dict[str, dict[str, str | list[str]]] | None = None


class PineconeIndexPort(Protocol):
    async def upsert(
        self,
        vectors: list[VectorRecord],
        namespace: str,
        show_progress: bool,
    ) -> object: ...

    async def query_vectors(self, request: IndexQuery) -> object: ...

    async def delete_filtered(
        self, metadata_filter: dict[str, dict[str, str]], namespace: str
    ) -> object: ...

    async def delete_ids(self, ids: list[str], namespace: str) -> object: ...

    async def list_paginated(self, prefix: str, limit: int, namespace: str) -> object: ...

    async def fetch(self, ids: list[str], namespace: str) -> object: ...

    async def describe_index_stats(self) -> object: ...


class VectorStore(Protocol):
    async def upsert_chunks(self, chunks: Sequence[EmbeddedChunk]) -> None: ...

    async def query_dense(self, vector: list[float], query: StoreQuery) -> list[ScoredChunk]: ...

    async def query_sparse(self, sparse: SparseVector, query: StoreQuery) -> list[ScoredChunk]: ...

    async def delete_document(self, document_id: str) -> None: ...

    async def delete_ids(self, ids: Sequence[str]) -> None: ...

    async def list_document_ids(self, document_id: str) -> list[str]: ...

    async def stored_document_state(self, document_id: str) -> StoredDocumentState: ...

    async def assert_dimension(self) -> None: ...


class PineconeQueryHit(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    id: str = ""
    score: float = 0.0
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)


class PineconeQueryPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    matches: list[PineconeQueryHit] = Field(default_factory=list)


class PineconeListedVector(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    id: str = ""


class PineconeListPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    vectors: list[PineconeListedVector] = Field(default_factory=list)


class PineconeFetchedVector(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    id: str = ""
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)


class PineconeFetchPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    vectors: dict[str, PineconeFetchedVector] = Field(default_factory=dict)


class IndexStatsPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    dimension: int = 0


class PineconeErrorBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message: str = ""


AsyncOp = Callable[..., Awaitable[object]]
_MISSING_NAMESPACE = 400


def _async_op(target: object, name: str) -> AsyncOp:
    return getattr(target, name)


class PineconeIndexAdapter:
    def __init__(self, index: object) -> None:
        self._index = index

    async def upsert(
        self,
        vectors: list[VectorRecord],
        namespace: str,
        show_progress: bool,
    ) -> object:
        return await _async_op(self._index, "upsert")(
            vectors=vectors,
            namespace=namespace,
            show_progress=show_progress,
        )

    async def query_vectors(self, request: IndexQuery) -> object:
        return await _async_op(self._index, "query")(
            top_k=request.top_k,
            vector=request.vector,
            sparse_vector=request.sparse_vector,
            namespace=request.namespace,
            filter=request.metadata_filter,
            include_metadata=True,
        )

    async def delete_filtered(
        self,
        metadata_filter: dict[str, dict[str, str]],
        namespace: str,
    ) -> object:
        return await _async_op(self._index, "delete")(
            filter=metadata_filter,
            namespace=namespace,
        )

    async def delete_ids(self, ids: list[str], namespace: str) -> object:
        return await _async_op(self._index, "delete")(ids=ids, namespace=namespace)

    async def list_paginated(self, prefix: str, limit: int, namespace: str) -> object:
        return await _async_op(self._index, "list_paginated")(
            prefix=prefix,
            limit=limit,
            namespace=namespace,
        )

    async def fetch(self, ids: list[str], namespace: str) -> object:
        return await _async_op(self._index, "fetch")(ids=ids, namespace=namespace)

    async def describe_index_stats(self) -> object:
        return await _async_op(self._index, "describe_index_stats")()

    async def close(self) -> None:
        closer = getattr(self._index, "close", None)
        if closer is None:
            return
        await closer()


class PineconeVectorStore:
    def __init__(self, index: PineconeIndexPort, namespace: str, dimensions: int) -> None:
        self._index: PineconeIndexPort = index
        self._namespace: str = namespace
        self._dimensions: int = dimensions

    async def upsert_chunks(self, chunks: Sequence[EmbeddedChunk]) -> None:
        records = [_vector_record(chunk) for chunk in chunks]
        if len(records) == 0:
            return
        try:
            await self._index.upsert(records, self._namespace, False)
        except Exception as exc:
            raise _map_index_error(exc) from None

    async def query_dense(self, vector: list[float], query: StoreQuery) -> list[ScoredChunk]:
        return await self._query(vector, None, query)

    async def query_sparse(self, sparse: SparseVector, query: StoreQuery) -> list[ScoredChunk]:
        sparse_values: SparseValuesDict = {
            "indices": list(sparse.indices),
            "values": list(sparse.values),
        }
        try:
            return await self._query(None, sparse_values, query)
        except PineconeUnavailable as exc:
            if "only sparse vector" not in str(exc).lower():
                raise
            return []

    async def delete_document(self, document_id: str) -> None:
        try:
            await self._index.delete_filtered(
                {"document_id": {"$eq": document_id}},
                self._namespace,
            )
        except Exception as exc:
            raise _map_index_error(exc) from None

    async def delete_ids(self, ids: Sequence[str]) -> None:
        stale = list(ids)
        if len(stale) == 0:
            return
        try:
            await self._index.delete_ids(stale, self._namespace)
        except Exception as exc:
            raise _map_index_error(exc) from None

    async def list_document_ids(self, document_id: str) -> list[str]:
        return await self._list_prefix(f"{document_id}#")

    async def stored_document_state(self, document_id: str) -> StoredDocumentState:
        listed = await self._list_prefix(f"{document_id}#")
        if len(listed) == 0:
            return StoredDocumentState()
        try:
            fetched = await self._index.fetch([listed[0]], self._namespace)
        except Exception as exc:
            raise _map_index_error(exc) from None
        payload = PineconeFetchPayload.model_validate(fetched, from_attributes=True)
        if listed[0] not in payload.vectors:
            return StoredDocumentState()
        metadata = payload.vectors[listed[0]].metadata
        return StoredDocumentState(metadata.content_hash, metadata.access_scope)

    async def assert_dimension(self) -> None:
        try:
            stats = await self._index.describe_index_stats()
        except Exception as exc:
            raise _map_index_error(exc) from None
        payload = IndexStatsPayload.model_validate(stats, from_attributes=True)
        if payload.dimension != self._dimensions:
            raise IndexDimensionMismatch(
                "Pinecone index dimension does not match the embedding model"
            )

    async def _query(
        self,
        vector: list[float] | None,
        sparse_vector: SparseValuesDict | None,
        query: StoreQuery,
    ) -> list[ScoredChunk]:
        request = IndexQuery(
            top_k=query.top_k,
            namespace=self._namespace,
            vector=vector,
            sparse_vector=sparse_vector,
            metadata_filter=_metadata_filter(query),
        )
        try:
            raw = await self._index.query_vectors(request)
        except Exception as exc:
            raise _map_index_error(exc) from None
        payload = PineconeQueryPayload.model_validate(raw, from_attributes=True)
        return [_scored(hit) for hit in payload.matches if hit.id != ""]

    async def _list_prefix(self, prefix: str) -> list[str]:
        try:
            raw = await self._index.list_paginated(prefix, 100, self._namespace)
        except Exception as exc:
            if _is_missing_namespace(exc):
                return []
            raise _map_index_error(exc) from None
        payload = PineconeListPayload.model_validate(raw, from_attributes=True)
        return [item.id for item in payload.vectors if item.id != ""]


def _vector_record(chunk: EmbeddedChunk) -> VectorRecord:
    record: VectorRecord = {
        "id": chunk.chunk.chunk_id,
        "values": list(chunk.dense),
        "metadata": _metadata_values(chunk.chunk.metadata),
    }
    if len(chunk.sparse.indices) > 0:
        record["sparse_values"] = {
            "indices": list(chunk.sparse.indices),
            "values": list(chunk.sparse.values),
        }
    return record


def _metadata_values(metadata: ChunkMetadata) -> dict[str, str]:
    return {
        "document_id": metadata.document_id,
        "chunk_id": metadata.chunk_id,
        "document_name": metadata.document_name,
        "source_type": metadata.source_type,
        "source_path": metadata.source_path,
        "section": metadata.section,
        "heading_path": metadata.heading_path,
        "document_version": metadata.document_version,
        "content_hash": metadata.content_hash,
        "access_scope": metadata.access_scope,
        "updated_at": metadata.updated_at,
        "content": metadata.content,
        "document_type": metadata.document_type,
    }


def _metadata_filter(query: StoreQuery) -> dict[str, dict[str, str | list[str]]]:
    filters: dict[str, dict[str, str | list[str]]] = {
        "access_scope": {"$in": list(query_access_scopes(query.access_scope))}
    }
    if query.document_type != "":
        filters["document_type"] = {"$eq": query.document_type}
    if query.document_id != "":
        filters["document_id"] = {"$eq": query.document_id}
    if query.source_path != "":
        filters["source_path"] = {"$eq": query.source_path}
    return filters


def _scored(hit: PineconeQueryHit) -> ScoredChunk:
    metadata = hit.metadata
    chunk_id = metadata.chunk_id
    if chunk_id == "":
        chunk_id = hit.id
        metadata = metadata.model_copy(update={"chunk_id": chunk_id})
    return ScoredChunk(chunk_id=chunk_id, score=hit.score, metadata=metadata)


def _http_status(exc: Exception) -> int:
    raw = getattr(exc, "status", 0)
    if isinstance(raw, int):
        return raw
    code = getattr(exc, "status_code", 0)
    if isinstance(code, int):
        return code
    return 0


def _pinecone_message(exc: Exception) -> str:
    raw = getattr(exc, "body", "")
    if not isinstance(raw, str) or raw.strip() == "":
        return ""
    try:
        payload = PineconeErrorBody.model_validate_json(raw)
    except ValidationError:
        return ""
    return payload.message.strip()


def _is_missing_namespace(exc: Exception) -> bool:
    if _http_status(exc) != _MISSING_NAMESPACE:
        return False
    return "document schema" not in _pinecone_message(exc).lower()


def _map_index_error(exc: Exception) -> Exception:
    name = type(exc).__name__
    if name in {"UnauthorizedException", "ForbiddenException"}:
        return PineconeAuthenticationError("Pinecone rejected the credentials")
    if isinstance(exc, IndexDimensionMismatch | PineconeUnavailable):
        return exc
    message = _pinecone_message(exc)
    if message == "":
        message = "Pinecone is unavailable"
    return PineconeUnavailable(message)
