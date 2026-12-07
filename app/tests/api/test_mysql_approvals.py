import asyncio

import httpx
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.clients.django import DjangoClient
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMResponse, TokenUsage
from app.main import app
from app.mcp.catalog import load_catalog
from app.mcp.ports import FallbackRequest
from app.mcp.service import MysqlFallbackService, MysqlRuntime, utc_now
from app.mcp.store import ApprovalStore
from app.mcp.validator import SqlPolicy
from app.schemas.mysql import QueryPage, SqlDraft
from app.tests.unit.test_mysql_fallback import _LIMITS, _SELECT, _catalog_text

_CONFIG = GenerationConfig(temperature=0.0, max_output_tokens=32, timeout_seconds=5.0)


class _QuietCompiler:
    provider_name = "xai"
    model_id = "configured-model"

    async def generate(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
    ) -> LLMResponse:
        del system_message, user_message, config
        return LLMResponse(
            text="The close is 1.50.",
            provider=self.provider_name,
            model=self.model_id,
            finish_reason="stop",
            usage=TokenUsage(input_tokens=1, output_tokens=1, total_tokens=2),
            request_id="provider-request-1",
            duration_seconds=0.01,
        )

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        schema: type[T],
    ) -> T:
        del system_message, user_message, config
        return schema.model_validate(
            SqlDraft(
                sql=_SELECT,
                parameters={"symbol": "ACME"},
                django_gap="No Django endpoint.",
            ).model_dump()
        )

    async def aclose(self) -> None:
        return None


class _Client:
    def __init__(self) -> None:
        self.calls = 0

    async def mysql_query(self, query: str, params: list[str]) -> QueryPage:
        del query, params
        self.calls += 1
        return QueryPage(status="ok", columns=["close"], rows=[{"close": "1.50"}], row_count=1)


def _service(tmp_path) -> tuple[MysqlFallbackService, _Client]:
    client = _Client()
    catalog = load_catalog(_catalog_text())
    runtime = MysqlRuntime(
        compiler=_QuietCompiler(),
        limiter=RateLimiter(10, 60),
        catalog=catalog,
        policy=SqlPolicy(catalog, _LIMITS),
        store=ApprovalStore(str(tmp_path / "approvals.sqlite")),
        client=client,
        clock=utc_now,
        database="reporting",
        ttl_seconds=600,
        row_limit=2,
    )
    return MysqlFallbackService(runtime), client


def test_approval_routes_use_the_authenticated_user(tmp_path) -> None:
    service, client = _service(tmp_path)
    pending = asyncio.run(
        service.propose(
            FallbackRequest(
                message="volume for ACME",
                config=_CONFIG,
                conversation_id="conversation-id",
                request_id="req-1",
                user_id="21",
            )
        )
    )
    assert pending.mysql_approval is not None
    approval_id = pending.mysql_approval.approval_id

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/auth/me/"):
            user_id = 22 if request.headers.get("authorization") == "Bearer other-token" else 21
            return httpx.Response(200, json={"id": user_id, "username": "alice"})
        return httpx.Response(404, json={"success": False})

    app.state.django_client = DjangoClient(
        "http://django.test/", transport=httpx.MockTransport(handler)
    )
    app.state.mysql_fallback = service
    app.state.llm_rate_limiter = RateLimiter(10, 60)
    try:
        with TestClient(app) as test_client:
            missing = test_client.get(f"/api/v1/mysql/approvals/{approval_id}")
            foreign = test_client.get(
                f"/api/v1/mysql/approvals/{approval_id}",
                headers={"Authorization": "Bearer other-token"},
            )
            approved = test_client.post(
                f"/api/v1/mysql/approvals/{approval_id}/approve",
                json={"comment": "Reviewed and approved"},
                headers={"Authorization": "Bearer owner-token"},
            )
    finally:
        for name in ("django_client", "mysql_fallback", "llm_rate_limiter", "llm_provider"):
            if hasattr(app.state, name):
                delattr(app.state, name)

    assert missing.status_code == 401
    assert foreign.status_code == 404
    assert approved.status_code == 200
    body = approved.json()
    assert body["success"] is True
    assert body["data"]["source"] == "mysql_mcp_fallback"
    assert "MySQL MCP fallback" in body["data"]["answer"]
    assert client.calls == 1
    assert "owner-token" not in approved.text
