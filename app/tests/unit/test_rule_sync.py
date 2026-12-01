import asyncio
import logging

import pytest

from app.core.config import Settings
from app.retrieval.exceptions import IndexDimensionMismatch, PineconeUnavailable
from app.rules.factory import RuleRuntimeCache
from app.rules.payload import compile_approved_config
from app.rules.ports import RuleRuntime
from app.rules.schemas import CompiledConfig, OwnedRule
from app.rules.service import ApprovedRuleSyncService, RuleContextSearchService
from app.tests.fakes.rules import FakeDenseEmbedder, FakeRuleReader, FakeRuleStore, LeakyRuleStore

_CONFIG_ID = "4e3ac2e0-08c0-4b8f-b1f5-119d74675b6d"
_OTHER_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
_TICK_ID = "bbbbbbbb-cccc-dddd-eeee-ffffffffffff"


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "PINECONE_RULES_INDEX_NAME": "market-data-approved-rules",
            "embedding_dimensions": 4,
        }
    )


def _compiled(asset_type: str = "ohlcv") -> CompiledConfig:
    column = "close" if asset_type == "ohlcv" else "quantity"
    message = "close must be positive" if asset_type == "ohlcv" else "quantity must be positive"
    return compile_approved_config(
        {
            "schema_version": 1,
            "asset_type": asset_type,
            "rules": [
                {
                    "rule_id": "positive_value",
                    "column": column,
                    "operator": "greater_than",
                    "value": 0,
                    "severity": "error",
                    "message": message,
                }
            ],
        },
        asset_type,
    )


def _rule(
    *,
    configuration_id: str = _CONFIG_ID,
    asset_type: str = "ohlcv",
    version: int = 1,
    status: str = "approved",
    description: str = "close must be positive",
) -> OwnedRule:
    compiled = CompiledConfig()
    if status == "approved":
        compiled = _compiled(asset_type)
    return OwnedRule(
        configuration_id=configuration_id,
        asset_type=asset_type,
        version=version,
        status=status,
        description=description,
        schema_version=compiled.schema_version,
        rules=tuple(compiled.rules),
    )


class _Cache(RuleRuntimeCache):
    def __init__(self, runtime: RuleRuntime) -> None:
        super().__init__(_settings())
        self._runtime = runtime
        self.opened = 0

    async def open(self) -> RuleRuntime:
        self.opened += 1
        return await super().open()


class _Run:
    def __init__(self) -> None:
        self.metadata: dict[str, str | int] = {}


def _stack(
    rule: OwnedRule,
    *,
    embed_fail: str = "",
    store_fail: str = "",
    store: FakeRuleStore | None = None,
):
    embedder = FakeDenseEmbedder(fail=embed_fail)
    chosen = store if store is not None else FakeRuleStore(fail=store_fail)
    runtime = RuleRuntime(
        embedder=embedder,
        store=chosen,
        index_name="market-data-approved-rules",
        dimensions=4,
    )
    cache = _Cache(runtime)
    reader = FakeRuleReader(rule)
    return ApprovedRuleSyncService(reader, cache), reader, cache, embedder, chosen


@pytest.mark.parametrize("status", ["draft", "rejected", "needs_review", "failed"])
def test_unapproved_versions_skip_without_opening_pinecone(status: str) -> None:
    service, _reader, cache, embedder, store = _stack(_rule(status=status))
    result = asyncio.run(service.sync("7", _CONFIG_ID, "Bearer secret-token", "req-1"))
    assert result.status == "skipped"
    assert result.version == 1
    assert result.index_name == "market-data-approved-rules"
    assert cache.opened == 0
    assert embedder.texts == []
    assert store.records == {}


def test_empty_approved_config_is_skipped() -> None:
    rule = _rule()
    empty = OwnedRule(
        configuration_id=rule.configuration_id,
        asset_type=rule.asset_type,
        version=1,
        status="approved",
        description=rule.description,
        schema_version=0,
        rules=(),
    )
    service, _reader, cache, _embedder, store = _stack(empty)
    result = asyncio.run(service.sync("7", _CONFIG_ID, "Bearer secret-token", "req-1"))
    assert result.status == "skipped"
    assert cache.opened == 0
    assert store.records == {}


def test_approved_rule_is_upserted_and_version_two_overwrites_it() -> None:
    service, reader, _cache, embedder, store = _stack(_rule(version=1))
    first = asyncio.run(service.sync("7", _CONFIG_ID, "Bearer secret-token", "req-1"))
    reader.rule = _rule(version=2, description="close must stay positive")
    second = asyncio.run(service.sync("7", _CONFIG_ID, "Bearer secret-token", "req-2"))
    assert first.status == "indexed"
    assert second.status == "indexed"
    assert second.version == 2
    assert len(store.records) == 1
    stored = store.records[f"rule:7:{_CONFIG_ID}"]
    assert stored.metadata.version == 2
    assert stored.metadata.record_type == "approved_rule"
    assert embedder.input_types == ["passage", "passage"]
    assert "secret-token" not in str(stored.metadata.model_dump())


def test_embedding_and_dimension_failures_do_not_upsert(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    embed_service, _reader, _cache, _embedder, embed_store = _stack(
        _rule(), embed_fail="unavailable"
    )
    with pytest.raises(PineconeUnavailable):
        asyncio.run(embed_service.sync("7", _CONFIG_ID, "Bearer secret-token", "req-1"))
    assert embed_store.records == {}
    dimension_service, _reader, _cache, _embedder, dimension_store = _stack(
        _rule(),
        store_fail="dimension",
    )
    with pytest.raises(IndexDimensionMismatch):
        asyncio.run(dimension_service.sync("7", _CONFIG_ID, "Bearer secret-token", "req-2"))
    assert dimension_store.records == {}
    assert "secret-token" not in caplog.text
    assert "close must be positive" not in caplog.text


def test_sync_trace_records_status_without_the_description(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run()
    monkeypatch.setattr("app.rules.service.get_current_run_tree", lambda: run)
    service, _reader, _cache, _embedder, _store = _stack(_rule())
    asyncio.run(service.sync("7", _CONFIG_ID, "Bearer secret-token", "req-9"))
    assert run.metadata["request_id"] == "req-9"
    assert run.metadata["configuration_id"] == _CONFIG_ID
    assert run.metadata["version"] == 1
    assert run.metadata["index_name"] == "market-data-approved-rules"
    assert run.metadata["status"] == "indexed"
    assert "close must be positive" not in str(run.metadata)
    assert "secret-token" not in str(run.metadata)


def test_search_is_isolated_by_user_and_asset_type() -> None:
    store = FakeRuleStore()
    first, _reader, cache, embedder, _store = _stack(_rule(), store=store)
    asyncio.run(first.sync("7", _CONFIG_ID, "Bearer secret-token", "req-1"))
    second, _reader, _cache, _embedder, _store = _stack(
        _rule(configuration_id=_OTHER_ID, description="close must be positive for bob"),
        store=store,
    )
    asyncio.run(second.sync("8", _OTHER_ID, "Bearer secret-token", "req-2"))
    third, _reader, _cache, _embedder, _store = _stack(
        _rule(
            configuration_id=_TICK_ID,
            asset_type="tick",
            description="quantity must be positive",
        ),
        store=store,
    )
    asyncio.run(third.sync("7", _TICK_ID, "Bearer secret-token", "req-3"))
    hits = asyncio.run(
        RuleContextSearchService(cache).search_similar_approved_rules(
            "7",
            "ohlcv",
            "close price must be positive",
        )
    )
    assert [hit.user_id for hit in hits] == ["7"]
    assert [hit.asset_type for hit in hits] == ["ohlcv"]
    assert hits[0].configuration_id == _CONFIG_ID
    assert hits[0].compiled_config_json != ""
    assert embedder.input_types[-1] == "query"
    assert store.queries[-1].user_id == "7"
    assert store.queries[-1].asset_type == "ohlcv"
    assert store.queries[-1].top_k == 3


def test_search_drops_hits_the_store_failed_to_filter() -> None:
    store = LeakyRuleStore()
    first, _reader, cache, _embedder, _store = _stack(_rule(), store=store)
    asyncio.run(first.sync("7", _CONFIG_ID, "Bearer secret-token", "req-1"))
    second, _reader, _cache, _embedder, _store = _stack(
        _rule(configuration_id=_OTHER_ID), store=store
    )
    asyncio.run(second.sync("9", _OTHER_ID, "Bearer secret-token", "req-2"))
    hits = asyncio.run(
        RuleContextSearchService(cache).search_similar_approved_rules(
            "7",
            "ohlcv",
            "close price must be positive",
            top_k=1,
        )
    )
    assert len(hits) == 1
    assert hits[0].user_id == "7"


@pytest.mark.parametrize(
    ("user_id", "asset_type", "query_text"),
    [("", "ohlcv", "close"), ("7", "options", "close"), ("7", "ohlcv", "   ")],
)
def test_search_rejects_unscoped_queries_without_opening_the_index(
    user_id: str,
    asset_type: str,
    query_text: str,
) -> None:
    _service, _reader, cache, _embedder, _store = _stack(_rule())
    hits = asyncio.run(
        RuleContextSearchService(cache).search_similar_approved_rules(
            user_id, asset_type, query_text
        )
    )
    assert hits == []
    assert cache.opened == 0
