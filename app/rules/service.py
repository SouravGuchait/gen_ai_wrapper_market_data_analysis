import logging

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from app.retrieval.embeddings import PASSAGE_INPUT, QUERY_INPUT
from app.retrieval.exceptions import (
    EmbeddingDimensionMismatch,
    EmbeddingError,
    IndexDimensionMismatch,
    PineconeUnavailable,
)
from app.rules.exceptions import RuleUpstreamInvalid
from app.rules.factory import RuleRuntimeCache
from app.rules.payload import prepare_rule
from app.rules.ports import ApprovedRuleReader, DenseEmbedder, RuleRuntime
from app.rules.schemas import (
    ASSET_TYPES,
    RECORD_TYPE,
    ApprovedRuleVector,
    OwnedRule,
    PreparedRule,
    RuleSearchHit,
    RuleSearchQuery,
    RuleSyncResult,
    RuleSyncStatus,
)

logger = logging.getLogger(__name__)
_MAX_TOP_K = 10
_HIDDEN_INPUTS = frozenset({"self", "authorization", "query_text"})


def _redact_trace_inputs(inputs: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in inputs.items() if key not in _HIDDEN_INPUTS}


def _redact_sync_output(result: object) -> dict[str, str | int]:
    if not isinstance(result, RuleSyncResult):
        return {"status": "unavailable"}
    return {
        "configuration_id": result.configuration_id,
        "version": result.version,
        "asset_type": result.asset_type,
        "index_name": result.index_name,
        "status": result.status,
    }


def _redact_search_output(result: object) -> dict[str, object]:
    if not isinstance(result, list):
        return {"hits": []}
    safe: list[dict[str, str | int | float]] = []
    for item in result:
        if not isinstance(item, RuleSearchHit):
            continue
        safe.append(
            {
                "configuration_id": item.configuration_id,
                "version": item.version,
                "asset_type": item.asset_type,
                "score": item.score,
            }
        )
    return {"hits": safe}


class ApprovedRuleSyncService:
    """Upsert the current approved rule for one configuration."""

    def __init__(self, reader: ApprovedRuleReader, cache: RuleRuntimeCache) -> None:
        self._reader = reader
        self._cache = cache

    @traceable(
        name="approved_rule_sync",
        run_type="chain",
        process_inputs=_redact_trace_inputs,
        process_outputs=_redact_sync_output,
    )
    async def sync(
        self,
        user_id: str,
        configuration_id: str,
        authorization: str,
        request_id: str,
    ) -> RuleSyncResult:
        if user_id.strip() == "" or user_id == "unknown":
            raise RuleUpstreamInvalid("Authentication service returned an invalid response")
        rule = await self._reader.read(configuration_id, authorization)
        result = await self._result_for(rule, user_id)
        _remember(_sync_trace(result, request_id))
        logger.info(
            "rule_sync request_id=%s user_id=%s configuration_id=%s version=%s index_name=%s status=%s",
            request_id,
            user_id,
            result.configuration_id,
            result.version,
            result.index_name,
            result.status,
        )
        return result

    async def _result_for(self, rule: OwnedRule, user_id: str) -> RuleSyncResult:
        if rule.status != "approved" or len(rule.rules) == 0:
            return _sync_result(rule, self._cache.index_name, "skipped")
        prepared = prepare_rule(rule, user_id)
        runtime = await self._cache.open()
        return await self._upsert(runtime, rule, prepared)

    async def _upsert(
        self,
        runtime: RuleRuntime,
        rule: OwnedRule,
        prepared: PreparedRule,
    ) -> RuleSyncResult:
        await runtime.store.assert_dimension()
        vector = await embed_rule(
            runtime.embedder,
            prepared.embedding_text,
            runtime.dimensions,
            PASSAGE_INPUT,
        )
        await runtime.store.upsert_rule(
            ApprovedRuleVector(prepared.vector_id, tuple(vector), prepared.metadata)
        )
        return _sync_result(rule, runtime.index_name, "indexed")


class RuleContextSearchService:
    """Find this caller's approved rules by meaning, before an LLM call."""

    def __init__(self, cache: RuleRuntimeCache) -> None:
        self._cache = cache

    @traceable(
        name="approved_rule_search",
        run_type="retriever",
        process_inputs=_redact_trace_inputs,
        process_outputs=_redact_search_output,
    )
    async def search_similar_approved_rules(
        self,
        user_id: str,
        asset_type: str,
        query_text: str,
        top_k: int = 3,
    ) -> list[RuleSearchHit]:
        bounded = _bounded_top_k(top_k)
        if not _searchable(user_id, asset_type, query_text):
            return []
        hits = await self._search(user_id, asset_type, query_text, bounded)
        _remember({"user_id": user_id, "asset_type": asset_type, "top_k": bounded})
        logger.info(
            "rule_search user_id=%s asset_type=%s top_k=%d hits=%d",
            user_id,
            asset_type,
            bounded,
            len(hits),
        )
        return hits

    async def _search(
        self,
        user_id: str,
        asset_type: str,
        query_text: str,
        top_k: int,
    ) -> list[RuleSearchHit]:
        runtime = await self._cache.open()
        await runtime.store.assert_dimension()
        vector = await embed_rule(runtime.embedder, query_text, runtime.dimensions, QUERY_INPUT)
        found = await runtime.store.query_rules(
            vector,
            RuleSearchQuery(user_id=user_id, asset_type=asset_type, top_k=top_k),
        )
        return [hit for hit in found if _same_scope(hit, user_id, asset_type)]


async def embed_rule(
    embedder: DenseEmbedder,
    text: str,
    dimensions: int,
    input_type: str,
) -> list[float]:
    try:
        rows = await embedder.embed_dense([text], input_type)
    except EmbeddingDimensionMismatch as exc:
        raise IndexDimensionMismatch(
            "Pinecone index dimension does not match the embedding model"
        ) from exc
    except EmbeddingError as exc:
        raise PineconeUnavailable("Pinecone is unavailable") from exc
    if len(rows) != 1:
        raise PineconeUnavailable("Pinecone is unavailable")
    vector = rows[0]
    if len(vector) != dimensions:
        raise IndexDimensionMismatch("Pinecone index dimension does not match the embedding model")
    return vector


def _sync_result(rule: OwnedRule, index_name: str, status: RuleSyncStatus) -> RuleSyncResult:
    return RuleSyncResult(
        configuration_id=rule.configuration_id,
        version=rule.version,
        asset_type=rule.asset_type,
        index_name=index_name,
        status=status,
    )


def _sync_trace(result: RuleSyncResult, request_id: str) -> dict[str, str | int]:
    return {
        "request_id": request_id,
        "configuration_id": result.configuration_id,
        "version": result.version,
        "index_name": result.index_name,
        "status": result.status,
    }


def _searchable(user_id: str, asset_type: str, query_text: str) -> bool:
    if user_id.strip() == "" or query_text.strip() == "":
        return False
    return asset_type in ASSET_TYPES


def _bounded_top_k(top_k: int) -> int:
    if top_k < 1:
        return 1
    if top_k > _MAX_TOP_K:
        return _MAX_TOP_K
    return top_k


def _same_scope(hit: RuleSearchHit, user_id: str, asset_type: str) -> bool:
    if hit.user_id != user_id:
        return False
    if hit.asset_type != asset_type:
        return False
    return hit.record_type == RECORD_TYPE


def _remember(fields: dict[str, str | int]) -> None:
    run_tree = get_current_run_tree()
    if run_tree is None:
        return
    for key, value in fields.items():
        run_tree.metadata[key] = value
