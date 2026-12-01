import asyncio

import pytest

from app.core.config import Settings
from app.retrieval.exceptions import IndexDimensionMismatch, RetrievalNotConfigured
from app.retrieval.index_admin import IndexCreateRequest
from app.rules.factory import prepare_rules_index, require_rules_dimension, rules_index_request
from app.rules.schemas import RECORD_TYPE, ApprovedRuleVector, RuleMetadata, RuleSearchQuery
from app.rules.store import PineconeRuleIndex, PineconeRuleStore


class _Admin:
    def __init__(self, exists: bool, dimension: int) -> None:
        self.exists = exists
        self.dimension = dimension
        self.created: IndexCreateRequest | None = None

    async def has_index(self, name: str) -> bool:
        del name
        return self.exists

    async def describe_index(self, name: str) -> object:
        return {"name": name, "host": "rules.svc.pinecone.io", "dimension": self.dimension}

    async def create_vector_index(self, request: IndexCreateRequest) -> object:
        self.created = request
        self.exists = True
        self.dimension = request.dimension
        return {"name": request.name}


class _DataIndex:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.vectors: list[dict[str, object]] = []
        self.filters: list[object] = []

    async def upsert(
        self,
        vectors: list[dict[str, object]],
        namespace: str,
        show_progress: bool,
    ) -> object:
        del namespace, show_progress
        self.vectors.extend(vectors)
        return {}

    async def query(
        self,
        top_k: int,
        vector: list[float],
        namespace: str,
        filter: dict[str, dict[str, str]],
        include_metadata: bool,
    ) -> object:
        del top_k, vector, namespace, include_metadata
        self.filters.append(filter)
        return {"matches": []}

    async def describe_index_stats(self) -> object:
        return {"dimension": self.dimension}

    async def close(self) -> None:
        return None


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "PINECONE_INDEX_NAME": "market-data-knowledge",
            "PINECONE_RULES_INDEX_NAME": "market-data-approved-rules",
            "embedding_dimensions": 1024,
            "pinecone_cloud": "AWS",
            "pinecone_region": "us-east-1",
            "pinecone_metric": "dotproduct",
        }
    )


def test_rules_index_request_is_dense_cosine_and_separate() -> None:
    request = rules_index_request(_settings())
    assert request.name == "market-data-approved-rules"
    assert request.name != "market-data-knowledge"
    assert request.dimension == 1024
    assert request.metric == "cosine"
    assert request.cloud == "aws"
    assert request.region == "us-east-1"


def test_rules_index_request_requires_region_and_dimensions() -> None:
    settings = Settings.model_validate(
        {
            "PINECONE_RULES_INDEX_NAME": "market-data-approved-rules",
            "embedding_dimensions": 0,
            "pinecone_region": "",
        }
    )
    with pytest.raises(RetrievalNotConfigured):
        rules_index_request(settings)


def test_blank_rules_index_name_uses_the_default() -> None:
    settings = Settings.model_validate({"PINECONE_RULES_INDEX_NAME": "  "})
    assert settings.pinecone_rules_index_name == "market-data-approved-rules"


def test_prepare_rules_index_creates_a_missing_index() -> None:
    admin = _Admin(exists=False, dimension=0)
    request = IndexCreateRequest(
        name="market-data-approved-rules",
        dimension=1024,
        metric="cosine",
        cloud="aws",
        region="us-east-1",
    )
    report = asyncio.run(prepare_rules_index(admin, request))
    assert report.status == "created"
    assert report.name == "market-data-approved-rules"
    assert report.host == "https://rules.svc.pinecone.io"
    assert admin.created == request


def test_prepare_rules_index_keeps_an_existing_matching_index() -> None:
    admin = _Admin(exists=True, dimension=1024)
    request = IndexCreateRequest(
        name="market-data-approved-rules",
        dimension=1024,
        metric="cosine",
        cloud="aws",
        region="us-east-1",
    )
    report = asyncio.run(prepare_rules_index(admin, request))
    assert report.status == "exists"
    assert admin.created is None


def test_prepare_rules_index_rejects_a_dimension_mismatch() -> None:
    admin = _Admin(exists=True, dimension=512)
    request = IndexCreateRequest(
        name="market-data-approved-rules",
        dimension=1024,
        metric="cosine",
        cloud="aws",
        region="us-east-1",
    )
    with pytest.raises(IndexDimensionMismatch):
        asyncio.run(prepare_rules_index(admin, request))
    assert admin.created is None


def test_missing_described_dimension_is_left_to_index_stats() -> None:
    require_rules_dimension({"host": "rules.svc.pinecone.io"}, 1024)


def test_store_checks_dimension_before_upsert() -> None:
    index = _DataIndex(dimension=4)
    store = PineconeRuleStore(PineconeRuleIndex(index), "approved-rules", 8)
    with pytest.raises(IndexDimensionMismatch):
        asyncio.run(store.assert_dimension())
    assert index.vectors == []


def test_store_query_filters_user_asset_and_record_type() -> None:
    index = _DataIndex(dimension=4)
    store = PineconeRuleStore(PineconeRuleIndex(index), "approved-rules", 4)
    record = ApprovedRuleVector(
        vector_id="rule:7:4e3ac2e0-08c0-4b8f-b1f5-119d74675b6d",
        values=(1.0, 0.0, 0.0, 0.0),
        metadata=RuleMetadata(
            record_type=RECORD_TYPE,
            user_id="7",
            configuration_id="4e3ac2e0-08c0-4b8f-b1f5-119d74675b6d",
            version=1,
            asset_type="ohlcv",
            description="close must be positive",
            compiled_config_json="{}",
            updated_at="2026-12-01T00:00:00Z",
        ),
    )
    asyncio.run(store.upsert_rule(record))
    asyncio.run(
        store.query_rules(
            [1.0, 0.0, 0.0, 0.0],
            RuleSearchQuery(user_id="7", asset_type="ohlcv", top_k=3),
        )
    )
    assert index.filters == [
        {
            "user_id": {"$eq": "7"},
            "asset_type": {"$eq": "ohlcv"},
            "record_type": {"$eq": "approved_rule"},
        }
    ]
    stored = index.vectors[0]["metadata"]
    assert isinstance(stored, dict)
    assert set(stored) == {
        "record_type",
        "user_id",
        "configuration_id",
        "version",
        "asset_type",
        "description",
        "compiled_config_json",
        "updated_at",
    }
    assert stored["version"] == 1
    assert "authorization" not in stored
