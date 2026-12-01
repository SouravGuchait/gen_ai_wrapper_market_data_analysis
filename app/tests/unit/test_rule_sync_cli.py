import asyncio

import httpx
import pytest

from app.clients.django import DjangoClient
from app.core.config import Settings
from app.retrieval.index_admin import IndexCreateReport
from app.rules.ports import RuleRuntime
from app.rules.schemas import RuleSyncResult
from app.rules.sync import main, upsert_approved_rule
from app.tests.fakes.rules import FakeDenseEmbedder, FakeRuleStore

_CONFIG_ID = "4e3ac2e0-08c0-4b8f-b1f5-119d74675b6d"


def test_create_index_command_uses_the_rules_index(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def fake_create(settings: Settings) -> IndexCreateReport:
        seen.append(settings.pinecone_rules_index_name)
        return IndexCreateReport(
            status="created",
            name=settings.pinecone_rules_index_name,
            host="https://rules.example.invalid",
        )

    monkeypatch.setattr("app.rules.sync.create_rules_index", fake_create)
    assert main(["create-index"]) == 0
    assert seen == ["market-data-approved-rules"]


def test_upsert_command_requires_a_token_and_a_uuid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DJANGO_ACCESS_TOKEN", raising=False)
    assert main(["upsert", "--configuration-id", _CONFIG_ID]) == 2
    monkeypatch.setenv("DJANGO_ACCESS_TOKEN", "token")
    assert main(["upsert", "--configuration-id", "not-a-uuid"]) == 2


def test_upsert_command_calls_the_shared_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def fake_upsert(configuration_id: str) -> RuleSyncResult:
        seen.append(configuration_id)
        return RuleSyncResult(
            configuration_id=configuration_id,
            version=1,
            asset_type="ohlcv",
            index_name="market-data-approved-rules",
            status="indexed",
        )

    monkeypatch.setenv("DJANGO_ACCESS_TOKEN", "token")
    monkeypatch.setattr("app.rules.sync.upsert_approved_rule", fake_upsert)
    assert main(["upsert", "--configuration-id", _CONFIG_ID]) == 0
    assert seen == [_CONFIG_ID]


def test_upsert_script_reads_django_and_writes_the_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeRuleStore()
    runtime = RuleRuntime(
        embedder=FakeDenseEmbedder(),
        store=store,
        index_name="market-data-approved-rules",
        dimensions=4,
    )
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path.endswith("/auth/me/"):
            return httpx.Response(200, json={"success": True, "data": {"id": 7}})
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "id": _CONFIG_ID,
                    "asset_type": "ohlcv",
                    "current_version": {
                        "version": 1,
                        "description": "close must be positive",
                        "status": "approved",
                        "compiled_config": {
                            "schema_version": 1,
                            "asset_type": "ohlcv",
                            "rules": [
                                {
                                    "rule_id": "close_positive",
                                    "column": "close",
                                    "operator": "greater_than",
                                    "value": 0,
                                    "severity": "error",
                                    "message": "close must be positive",
                                }
                            ],
                        },
                    },
                },
            },
        )

    def client_factory(base_url: str, **kwargs: object) -> DjangoClient:
        del kwargs
        return DjangoClient(base_url, transport=httpx.MockTransport(handler))

    async def fake_connect(_settings: Settings) -> RuleRuntime:
        return runtime

    monkeypatch.setenv("DJANGO_ACCESS_TOKEN", "script-token")
    monkeypatch.setattr("app.rules.sync.DjangoClient", client_factory)
    monkeypatch.setattr("app.rules.factory.connect_rules_index", fake_connect)
    result = asyncio.run(upsert_approved_rule(_CONFIG_ID))
    assert result.status == "indexed"
    assert result.version == 1
    assert store.records[f"rule:7:{_CONFIG_ID}"].metadata.version == 1
    assert seen == [
        ("GET", "/api/v1/auth/me/"),
        ("GET", f"/api/v1/rules/{_CONFIG_ID}/"),
    ]
    assert "script-token" not in str(store.records[f"rule:7:{_CONFIG_ID}"].metadata.model_dump())
