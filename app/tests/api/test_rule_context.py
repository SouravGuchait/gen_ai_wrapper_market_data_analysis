import httpx
import pytest
from fastapi.testclient import TestClient

from app.clients.django import DjangoClient
from app.core.config import Settings
from app.main import app
from app.rules.factory import RuleRuntimeCache
from app.rules.ports import RuleRuntime
from app.tests.fakes.rules import FakeDenseEmbedder, FakeRuleStore

_CONFIG_ID = "4e3ac2e0-08c0-4b8f-b1f5-119d74675b6d"
_TOKEN = "test-access-token"


def _settings() -> Settings:
    return Settings.model_validate({"PINECONE_RULES_INDEX_NAME": "market-data-approved-rules"})


def _compiled(asset_type: str = "ohlcv") -> dict[str, object]:
    column = "close" if asset_type == "ohlcv" else "quantity"
    return {
        "schema_version": 1,
        "asset_type": asset_type,
        "rules": [
            {
                "rule_id": "positive_value",
                "column": column,
                "operator": "greater_than",
                "value": 0,
                "severity": "error",
                "message": f"{column} must be positive",
            }
        ],
    }


def _rule_body(
    *,
    status: str,
    compiled: object,
    version: int = 1,
    asset_type: str = "ohlcv",
    description: str = "close must be positive",
    configuration_id: str = _CONFIG_ID,
) -> dict[str, object]:
    return {
        "success": True,
        "data": {
            "id": configuration_id,
            "asset_type": asset_type,
            "current_version": {
                "version": version,
                "description": description,
                "status": status,
                "compiled_config": compiled,
            },
        },
    }


class _Cache(RuleRuntimeCache):
    def __init__(self, runtime: RuleRuntime) -> None:
        super().__init__(_settings())
        self._runtime = runtime
        self.opened = 0

    async def open(self) -> RuleRuntime:
        self.opened += 1
        return await super().open()

    async def aclose(self) -> None:
        return None


def _clear_state() -> None:
    for name in ("django_client", "rule_runtime_cache"):
        if hasattr(app.state, name):
            delattr(app.state, name)


def _rules_response(
    request: httpx.Request,
    configuration_id: str,
    status_code: int,
    body: dict[str, object] | None,
) -> httpx.Response:
    if request.method != "GET":
        return httpx.Response(500, json={"success": False})
    if request.url.path.endswith(f"/rules/{configuration_id}/"):
        return httpx.Response(status_code, json=body or {"success": False})
    return httpx.Response(404, json={"success": False, "data": None})


def _transport(
    seen: list[tuple[str, str]],
    configuration_id: str,
    status_code: int,
    body: dict[str, object] | None,
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path.endswith("/auth/me/"):
            return httpx.Response(200, json={"success": True, "data": {"id": 7}})
        return _rules_response(request, configuration_id, status_code, body)

    return httpx.MockTransport(handler)


def _ready_cache(embed_fail: str, store_fail: str) -> _Cache:
    return _Cache(
        RuleRuntime(
            embedder=FakeDenseEmbedder(fail=embed_fail),
            store=FakeRuleStore(fail=store_fail),
            index_name="market-data-approved-rules",
            dimensions=4,
        )
    )


def _post(
    body: dict[str, object] | None,
    *,
    token: str | None = _TOKEN,
    configuration_id: str = _CONFIG_ID,
    status_code: int = 200,
    embed_fail: str = "",
    store_fail: str = "",
    cache: _Cache | None = None,
) -> tuple[int, dict[str, object], list[tuple[str, str]], _Cache, FakeRuleStore]:
    seen: list[tuple[str, str]] = []
    if cache is None:
        cache = _ready_cache(embed_fail, store_fail)
    runtime = cache._runtime
    if runtime is None:
        raise AssertionError("rule test cache is missing its runtime")
    store = runtime.store
    if not isinstance(store, FakeRuleStore):
        raise AssertionError("rule test cache is missing its store")
    app.state.django_client = DjangoClient(
        "http://django.test/",
        transport=_transport(seen, configuration_id, status_code, body),
    )
    app.state.rule_runtime_cache = cache
    headers = {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/v1/rules/{configuration_id}/context/",
                headers=headers,
            )
    finally:
        _clear_state()
    payload = response.json()
    if not isinstance(payload, dict):
        payload = {}
    return response.status_code, payload, seen, cache, store


def test_context_indexes_an_approved_rule() -> None:
    status_code, payload, seen, cache, store = _post(
        _rule_body(status="approved", compiled=_compiled())
    )
    assert status_code == 200
    assert payload == {
        "configuration_id": _CONFIG_ID,
        "version": 1,
        "asset_type": "ohlcv",
        "index_name": "market-data-approved-rules",
        "status": "indexed",
    }
    assert cache.opened == 1
    stored = store.records[f"rule:7:{_CONFIG_ID}"]
    assert stored.metadata.version == 1
    assert _TOKEN not in str(stored.metadata.model_dump())
    assert all(method == "GET" for method, _path in seen)
    assert not any("approve" in path or "reject" in path for _method, path in seen)


def test_context_overwrites_the_same_vector_on_version_two() -> None:
    _status, _payload, _seen, cache, store = _post(
        _rule_body(status="approved", compiled=_compiled())
    )
    status_code, payload, _seen, _cache, same_store = _post(
        _rule_body(
            status="approved",
            compiled=_compiled(),
            version=2,
            description="close must stay positive",
        ),
        cache=cache,
    )
    assert same_store is store
    assert status_code == 200
    assert payload["status"] == "indexed"
    assert payload["version"] == 2
    assert len(store.records) == 1
    assert store.records[f"rule:7:{_CONFIG_ID}"].metadata.version == 2


@pytest.mark.parametrize("status", ["draft", "rejected", "needs_review", "failed"])
def test_context_skips_unapproved_rules(status: str) -> None:
    status_code, payload, seen, cache, store = _post(
        _rule_body(status=status, compiled=_compiled())
    )
    assert status_code == 200
    assert payload["status"] == "skipped"
    assert cache.opened == 0
    assert store.records == {}
    assert all(method == "GET" for method, _path in seen)


def test_context_skips_an_approved_rule_with_an_empty_config() -> None:
    status_code, payload, _seen, cache, store = _post(_rule_body(status="approved", compiled=None))
    assert status_code == 200
    assert payload["status"] == "skipped"
    assert cache.opened == 0
    assert store.records == {}


def test_context_returns_404_for_another_users_configuration() -> None:
    status_code, payload, _seen, cache, store = _post(
        {"success": False, "data": None},
        status_code=404,
    )
    assert status_code == 404
    assert payload["errors"] == ["Validation configuration was not found"]
    assert cache.opened == 0
    assert store.records == {}


def test_context_requires_a_bearer_token() -> None:
    status_code, payload, seen, _cache, store = _post(
        _rule_body(status="approved", compiled=_compiled()),
        token=None,
    )
    assert status_code == 401
    assert seen == []
    assert store.records == {}
    assert "detail" in payload or "errors" in payload


def test_pinecone_and_embedding_failures_are_503_and_do_not_approve() -> None:
    status_code, payload, seen, _cache, store = _post(
        _rule_body(status="approved", compiled=_compiled()),
        store_fail="upsert",
    )
    assert status_code == 503
    assert payload["success"] is False
    assert store.records == {}
    assert all(method == "GET" for method, _path in seen)
    embed_status, embed_payload, embed_seen, _cache, embed_store = _post(
        _rule_body(status="approved", compiled=_compiled()),
        embed_fail="unavailable",
    )
    assert embed_status == 503
    assert embed_payload["errors"] == ["Pinecone is unavailable"]
    assert embed_store.records == {}
    assert all(method == "GET" for method, _path in embed_seen)


def test_context_rejects_a_jwt_and_market_data_fields() -> None:
    jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.signature12"
    status_code, payload, _seen, cache, store = _post(
        _rule_body(
            status="approved", compiled=_compiled(), description=f"close must be positive {jwt}"
        )
    )
    assert status_code == 400
    assert payload["errors"] == ["Rule payload contains forbidden fields"]
    assert jwt not in str(payload)
    assert cache.opened == 0
    assert store.records == {}
    market_status, market_payload, _seen, _cache, market_store = _post(
        _rule_body(status="approved", compiled={"trades": [{"close": 1}], "rows": []})
    )
    assert market_status == 400
    assert market_payload["errors"] == ["Rule payload contains forbidden fields"]
    assert market_store.records == {}


def test_context_rejects_a_bad_configuration_id() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"success": True, "data": {"id": 7}})

    app.state.django_client = DjangoClient(
        "http://django.test/",
        transport=httpx.MockTransport(handler),
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/rules/not-a-uuid/context/",
                headers={"Authorization": f"Bearer {_TOKEN}"},
            )
    finally:
        _clear_state()
    assert response.status_code == 422
