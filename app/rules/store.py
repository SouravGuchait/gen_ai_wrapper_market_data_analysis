from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import ClassVar, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.exceptions import IndexDimensionMismatch
from app.retrieval.vector_store import IndexStatsPayload, _map_index_error
from app.rules.payload import assert_metadata_safe, metadata_values
from app.rules.schemas import RECORD_TYPE, ApprovedRuleVector, RuleSearchHit, RuleSearchQuery

RULES_NAMESPACE = "approved-rules"


class RuleVectorRecord(TypedDict):
    id: str
    values: list[float]
    metadata: dict[str, str | int]


@dataclass(frozen=True)
class RuleIndexQuery:
    top_k: int
    namespace: str
    vector: list[float]
    metadata_filter: dict[str, dict[str, str]]


class RuleMatchMetadata(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", from_attributes=True)

    record_type: str = ""
    user_id: str = ""
    configuration_id: str = ""
    version: int = 0
    asset_type: str = ""
    description: str = ""
    compiled_config_json: str = ""
    updated_at: str = ""


class RuleQueryHit(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", from_attributes=True)

    id: str = ""
    score: float = 0.0
    metadata: RuleMatchMetadata = Field(default_factory=RuleMatchMetadata)


class RuleQueryPayload(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", from_attributes=True)

    matches: list[RuleQueryHit] = Field(default_factory=list)


class PineconeRuleIndex:
    def __init__(self, index: object) -> None:
        self._index = index

    async def upsert_vectors(self, vectors: list[RuleVectorRecord], namespace: str) -> None:
        await _call(self._index, "upsert")(
            vectors=vectors,
            namespace=namespace,
            show_progress=False,
        )

    async def query_vectors(self, request: RuleIndexQuery) -> object:
        return await _call(self._index, "query")(
            top_k=request.top_k,
            vector=request.vector,
            namespace=request.namespace,
            filter=request.metadata_filter,
            include_metadata=True,
        )

    async def describe_index_stats(self) -> object:
        return await _call(self._index, "describe_index_stats")()

    async def close(self) -> None:
        closer = getattr(self._index, "close", None)
        if closer is None:
            return
        await closer()


class PineconeRuleStore:
    """Dense cosine store for one approved rule per user and configuration."""

    def __init__(self, index: PineconeRuleIndex, namespace: str, dimensions: int) -> None:
        self._index = index
        self._namespace = namespace
        self._dimensions = dimensions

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

    async def upsert_rule(self, record: ApprovedRuleVector) -> None:
        assert_metadata_safe(record.metadata)
        if len(record.values) != self._dimensions:
            raise IndexDimensionMismatch(
                "Pinecone index dimension does not match the embedding model"
            )
        try:
            await self._index.upsert_vectors([_vector_record(record)], self._namespace)
        except Exception as exc:
            raise _map_index_error(exc) from None

    async def query_rules(self, vector: list[float], query: RuleSearchQuery) -> list[RuleSearchHit]:
        request = RuleIndexQuery(
            top_k=query.top_k,
            namespace=self._namespace,
            vector=vector,
            metadata_filter=_rule_filter(query),
        )
        try:
            raw = await self._index.query_vectors(request)
        except Exception as exc:
            raise _map_index_error(exc) from None
        payload = RuleQueryPayload.model_validate(raw, from_attributes=True)
        return _owned_hits(payload.matches, query)


_AsyncOp = Callable[..., Awaitable[object]]


def _call(target: object, name: str) -> _AsyncOp:
    return getattr(target, name)


def _vector_record(record: ApprovedRuleVector) -> RuleVectorRecord:
    return {
        "id": record.vector_id,
        "values": list(record.values),
        "metadata": metadata_values(record.metadata),
    }


def _rule_filter(query: RuleSearchQuery) -> dict[str, dict[str, str]]:
    return {
        "user_id": {"$eq": query.user_id},
        "asset_type": {"$eq": query.asset_type},
        "record_type": {"$eq": RECORD_TYPE},
    }


def _owned_hits(matches: list[RuleQueryHit], query: RuleSearchQuery) -> list[RuleSearchHit]:
    hits: list[RuleSearchHit] = []
    for match in matches:
        if match.id == "" or match.metadata.configuration_id == "":
            continue
        hit = _hit(match)
        if not _same_owner(hit, query):
            continue
        hits.append(hit)
    return hits


def _hit(match: RuleQueryHit) -> RuleSearchHit:
    metadata = match.metadata
    return RuleSearchHit(
        score=match.score,
        description=metadata.description,
        version=metadata.version,
        compiled_config_json=metadata.compiled_config_json,
        configuration_id=metadata.configuration_id,
        asset_type=metadata.asset_type,
        user_id=metadata.user_id,
        record_type=metadata.record_type,
    )


def _same_owner(hit: RuleSearchHit, query: RuleSearchQuery) -> bool:
    if hit.user_id != query.user_id:
        return False
    if hit.asset_type != query.asset_type:
        return False
    return hit.record_type == RECORD_TYPE
