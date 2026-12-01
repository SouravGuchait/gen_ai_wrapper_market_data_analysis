from collections.abc import Sequence

from app.retrieval.exceptions import IndexDimensionMismatch, PineconeUnavailable
from app.rules.exceptions import RuleNotFound
from app.rules.schemas import (
    RECORD_TYPE,
    ApprovedRuleVector,
    OwnedRule,
    RuleSearchHit,
    RuleSearchQuery,
)


class FakeDenseEmbedder:
    def __init__(self, dimensions: int = 4, fail: str = "") -> None:
        self.dimensions = dimensions
        self.fail = fail
        self.texts: list[str] = []
        self.input_types: list[str] = []

    async def embed_dense(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        self.texts.extend(texts)
        self.input_types.append(input_type)
        if self.fail == "unavailable":
            raise PineconeUnavailable("Pinecone is unavailable")
        if self.fail == "dimension":
            return [[0.0] * (self.dimensions + 1) for _text in texts]
        return [_vector(text, self.dimensions) for text in texts]


class FakeRuleStore:
    def __init__(self, dimension: int = 4, fail: str = "") -> None:
        self.dimension = dimension
        self.fail = fail
        self.records: dict[str, ApprovedRuleVector] = {}
        self.queries: list[RuleSearchQuery] = []

    async def assert_dimension(self) -> None:
        if self.fail == "dimension":
            raise IndexDimensionMismatch(
                "Pinecone index dimension does not match the embedding model"
            )

    async def upsert_rule(self, record: ApprovedRuleVector) -> None:
        if self.fail == "upsert":
            raise PineconeUnavailable("Pinecone is unavailable")
        self.records[record.vector_id] = record

    async def query_rules(self, vector: list[float], query: RuleSearchQuery) -> list[RuleSearchHit]:
        if self.fail == "query":
            raise PineconeUnavailable("Pinecone is unavailable")
        self.queries.append(query)
        scored = [
            _hit(record, _score(vector, record.values))
            for record in self.records.values()
            if _visible(record, query)
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[: query.top_k]


class LeakyRuleStore(FakeRuleStore):
    async def query_rules(self, vector: list[float], query: RuleSearchQuery) -> list[RuleSearchHit]:
        del vector
        self.queries.append(query)
        return [_hit(record, 1.0) for record in self.records.values()]


class FakeRuleReader:
    def __init__(self, rule: OwnedRule) -> None:
        self.rule = rule
        self.calls: list[tuple[str, str]] = []

    async def read(self, configuration_id: str, authorization: str) -> OwnedRule:
        self.calls.append((configuration_id, authorization))
        if self.rule.configuration_id != configuration_id:
            raise RuleNotFound("Validation configuration was not found")
        return self.rule


def _vector(text: str, dimensions: int) -> list[float]:
    vector = [0.0] * dimensions
    lowered = text.lower()
    if "close" in lowered:
        vector[0] = 1.0
        return vector
    if "quantity" in lowered or "tick" in lowered:
        vector[1] = 1.0
        return vector
    vector[2] = 1.0
    return vector


def _score(left: list[float], right: tuple[float, ...]) -> float:
    return sum(item * other for item, other in zip(left, right, strict=True))


def _visible(record: ApprovedRuleVector, query: RuleSearchQuery) -> bool:
    metadata = record.metadata
    if metadata.user_id != query.user_id:
        return False
    if metadata.asset_type != query.asset_type:
        return False
    return metadata.record_type == RECORD_TYPE


def _hit(record: ApprovedRuleVector, score: float) -> RuleSearchHit:
    metadata = record.metadata
    return RuleSearchHit(
        score=score,
        description=metadata.description,
        version=metadata.version,
        compiled_config_json=metadata.compiled_config_json,
        configuration_id=metadata.configuration_id,
        asset_type=metadata.asset_type,
        user_id=metadata.user_id,
        record_type=metadata.record_type,
    )
