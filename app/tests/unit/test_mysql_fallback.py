import asyncio
import json
import logging
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import anyio
import httpx
import pytest
from fastmcp import Client
from fastmcp.client.client import CallToolResult as ClientToolResult
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel

from app.clients.django import DjangoClient
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMResponse, SelectedToolCall, TokenUsage
from app.mcp.catalog import load_catalog
from app.mcp.client import LangchainMysqlClient, page_from_call
from app.mcp.exceptions import (
    MysqlApprovalConflict,
    MysqlApprovalExpired,
    MysqlMalformedResponse,
    MysqlMcpUnavailable,
    MysqlPolicyError,
    MysqlQueryTimeout,
)
from app.mcp.gateway import ReadOnlyGateway
from app.mcp.limits import QueryLimits, cell_text
from app.mcp.ports import FallbackRequest
from app.mcp.server import build_mysql_server
from app.mcp.service import (
    MysqlFallbackService,
    MysqlRuntime,
    bind_parameters,
    redact_fallback_inputs,
    redact_fallback_output,
)
from app.mcp.store import ApprovalStore
from app.mcp.stream_log import quiet_closed_streams
from app.mcp.validator import SqlPolicy, driver_statement
from app.schemas.analytics import AnalyticsAnswer, AnalyticsData
from app.schemas.mysql import QueryPage, SqlDraft
from app.security.pipeline import GuardrailPipeline
from app.services.analytics_service import (
    AnalyticsAssistant,
    AnalyticsReferenceLookup,
    AnalyticsRequest,
)
from app.tools.django_analytics import AnalyticsToolCatalog, DjangoAnalyticsExecutor

_CONFIG = GenerationConfig(temperature=0.0, max_output_tokens=64, timeout_seconds=5.0)
_LIMITS = QueryLimits(
    max_query_chars=2000,
    max_joins=3,
    max_rows=2,
    max_response_bytes=80,
    timeout_seconds=0.05,
)
_SELECT = "SELECT close FROM reporting.shared_daily_bars WHERE symbol = :symbol"
_USER_SELECT = (
    "SELECT portfolio_name FROM reporting.user_portfolios "
    "WHERE owner_user_id = :requester_user_id"
)


class _Compiler:
    provider_name = "xai"
    model_id = "configured-model"

    def __init__(self, draft: SqlDraft, text: str) -> None:
        self.draft = draft
        self.text = text
        self.generations = 0

    async def generate(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
    ) -> LLMResponse:
        del system_message, config
        self.generations += 1
        self.prompt = user_message
        return LLMResponse(
            text=self.text,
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
        return schema.model_validate(self.draft.model_dump())

    async def aclose(self) -> None:
        return None


class _Client:
    def __init__(self, page: QueryPage | None = None, error: Exception | None = None) -> None:
        self.page = (
            page
            if page is not None
            else QueryPage(status="ok", columns=["close"], rows=[{"close": "1.50"}], row_count=1)
        )
        self.error = error
        self.calls: list[tuple[str, list[str]]] = []

    async def mysql_query(self, query: str, params: list[str]) -> QueryPage:
        self.calls.append((query, params))
        if self.error is not None:
            raise self.error
        return self.page


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


class _Rows:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows
        self.statements: list[str] = []

    async def fetch(
        self,
        statement: str,
        params: list[str],
        row_cap: int,
    ) -> list[dict[str, object]]:
        del params, row_cap
        self.statements.append(statement)
        return self.rows


class _Slow:
    async def fetch(
        self,
        statement: str,
        params: list[str],
        row_cap: int,
    ) -> list[dict[str, object]]:
        del statement, params, row_cap
        await asyncio.sleep(0.2)
        return []


def _catalog_text() -> str:
    return json.dumps(
        [
            {
                "name": "reporting.shared_daily_bars",
                "ownership": "shared",
                "user_column": "",
                "description": "Shared imported daily bars with no per-user rows.",
                "columns": [
                    {"name": "symbol", "type": "varchar", "description": "Instrument symbol"},
                    {"name": "trading_date", "type": "date", "description": "Trading date"},
                    {"name": "close", "type": "decimal", "description": "Close price"},
                ],
            },
            {
                "name": "reporting.user_portfolios",
                "ownership": "user",
                "user_column": "owner_user_id",
                "description": "Portfolios limited to the authenticated user.",
                "columns": [
                    {
                        "name": "owner_user_id",
                        "type": "varchar",
                        "description": "Owner from auth me",
                    },
                    {"name": "portfolio_name", "type": "varchar", "description": "Portfolio name"},
                ],
            },
        ]
    )


def _policy() -> SqlPolicy:
    return SqlPolicy(load_catalog(_catalog_text()), _LIMITS)


def _draft(sql: str, parameters: dict[str, str] | None = None) -> SqlDraft:
    return SqlDraft(
        sql=sql,
        parameters={} if parameters is None else parameters,
        django_gap="Django has no volume indicator endpoint.",
    )


def _service(
    tmp_path: Path,
    draft: SqlDraft,
    client: _Client,
    text: str = "The close is 1.50.",
) -> tuple[MysqlFallbackService, _Compiler, _Clock]:
    clock = _Clock()
    compiler = _Compiler(draft, text)
    runtime = MysqlRuntime(
        compiler=compiler,
        limiter=RateLimiter(10, 60),
        catalog=load_catalog(_catalog_text()),
        policy=_policy(),
        store=ApprovalStore(str(tmp_path / "approvals.sqlite")),
        client=client,
        clock=clock,
        database="reporting",
        ttl_seconds=600,
        row_limit=2,
    )
    return MysqlFallbackService(runtime), compiler, clock


def _request() -> FallbackRequest:
    return FallbackRequest(
        message="UNIQUE-QUESTION-TEXT volume for ACME",
        config=_CONFIG,
        conversation_id="conversation-id",
        request_id="req-1",
        user_id="21",
    )


def _code(sql: str, parameters: dict[str, str] | None = None, user_id: str = "21") -> str:
    verdict = _policy().validate(sql, {} if parameters is None else parameters, user_id)
    return verdict.code


def test_valid_select_is_accepted_and_writes_are_rejected() -> None:
    verdict = _policy().validate(_SELECT, {"symbol": "ACME"}, "21")
    assert verdict.accepted is True
    assert verdict.views == ["reporting.shared_daily_bars"]
    assert verdict.scope == "shared"
    assert _code("INSERT INTO reporting.shared_daily_bars (close) VALUES (1)") == "insert"
    assert _code("UPDATE reporting.shared_daily_bars SET close = 1") == "update"
    assert _code("DELETE FROM reporting.shared_daily_bars") == "delete"
    assert _code("DROP TABLE reporting.shared_daily_bars") == "drop"
    assert _code(f"{_SELECT}; DROP TABLE reporting.shared_daily_bars") == "multi_statement"


def test_sql_policy_rejects_scope_injection_and_unsafe_sql() -> None:
    assert _code("SELECT volume FROM reporting.shared_daily_bars") == "unauthorized_column"
    assert _code("SELECT * FROM reporting.shared_daily_bars") == "unauthorized_column"
    assert _code("SELECT close FROM reporting.secret_bars") == "unauthorized_table"
    assert _code("SELECT close FROM mda_price") == "unauthorized_table"
    assert _code("SELECT table_name FROM information_schema.tables") == "unauthorized_table"
    assert _code("SELECT portfolio_name FROM reporting.user_portfolios") == "missing_user_scope"
    assert _code(_USER_SELECT, {"requester_user_id": "7"}, "21") == "cross_user"
    owned = _policy().validate(_USER_SELECT, {"requester_user_id": "21"}, "21")
    assert owned.accepted is True
    injected = "SELECT close FROM reporting.shared_daily_bars WHERE symbol = 'A' OR '1' = '1'"
    assert _code(injected) == "injection"
    assert _code("SELECT SLEEP(1)") == "unsafe_function"
    outfile = "SELECT close FROM reporting.shared_daily_bars INTO OUTFILE '/tmp/bars.csv'"
    assert _code(outfile) == "outfile"
    assert _code("SELECT close FROM reporting.shared_daily_bars FOR UPDATE") == "policy"


def test_driver_statement_uses_pyformat_outside_string_literals() -> None:
    rendered = driver_statement(
        "SELECT close FROM reporting.shared_daily_bars WHERE note = 'see :symbol' AND symbol = :symbol"
    )
    assert "symbol = %s" in rendered
    assert "'see :symbol'" in rendered


def test_cell_text_preserves_decimal_precision_and_nulls() -> None:
    assert cell_text(None) is None
    assert cell_text(Decimal("1.2500")) == "1.2500"
    rendered = cell_text(datetime(2026, 12, 4, tzinfo=UTC))
    assert rendered is not None
    assert rendered.startswith("2026-12-04")


def test_row_byte_and_timeout_limits() -> None:
    wide: list[dict[str, object]] = [
        {"close": "1234567890", "symbol": "ACME-LONG-NAME"} for _ in range(3)
    ]
    gateway = ReadOnlyGateway(_Rows(wide), _LIMITS)
    page = asyncio.run(gateway.fetch_page(_SELECT, ["ACME"]))
    assert page.truncated is True
    assert page.byte_limited is True
    assert page.row_count < 3
    slow = ReadOnlyGateway(_Slow(), _LIMITS)
    with pytest.raises(MysqlQueryTimeout):
        asyncio.run(slow.fetch_page(_SELECT, ["ACME"]))


def test_disabled_schema_does_not_call_the_model_or_mysql(tmp_path) -> None:
    client = _Client()
    service, compiler, _clock = _service(tmp_path, _draft(_SELECT), client)
    service._runtime.catalog = load_catalog("")
    answer = asyncio.run(service.propose(_request()))
    assert answer.status == "unsupported"
    assert "no approved reporting views" in answer.answer
    assert compiler.generations == 0
    assert client.calls == []


def test_propose_waits_for_approval_and_overwrites_the_user_id(tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO)
    draft = _draft(_USER_SELECT, {"requester_user_id": "999"})
    client = _Client()
    service, _compiler, _clock = _service(tmp_path, draft, client)
    answer = asyncio.run(service.propose(_request()))
    assert answer.status == "approval_required"
    assert answer.mysql_approval is not None
    assert answer.mysql_approval.parameters["requester_user_id"] == "21"
    assert answer.mysql_approval.source == "mysql_mcp_fallback"
    assert client.calls == []
    assert "UNIQUE-QUESTION-TEXT" not in caplog.text
    assert "999" not in caplog.text
    assert "req-1" in caplog.text
    assert "21" in caplog.text


def test_insert_draft_is_not_executed(tmp_path) -> None:
    sql = "INSERT INTO reporting.shared_daily_bars (close) VALUES (1)"
    client = _Client()
    service, _compiler, _clock = _service(tmp_path, _draft(sql), client)
    answer = asyncio.run(service.propose(_request()))
    assert answer.status == "failed"
    assert "INSERT" in answer.answer
    assert client.calls == []


def test_approved_query_executes_and_labels_the_fallback(tmp_path) -> None:
    client = _Client()
    service, compiler, _clock = _service(tmp_path, _draft(_SELECT, {"symbol": "ACME"}), client)
    pending = asyncio.run(service.propose(_request()))
    assert pending.mysql_approval is not None
    result = asyncio.run(
        service.approve(pending.mysql_approval.approval_id, "21", "Reviewed", "req-2")
    )
    assert client.calls == [(_SELECT, ["ACME"])]
    assert result.answer == (
        "This result came from an approved MySQL MCP fallback query, not the Django analytics API."
    )
    assert "1.50" not in result.answer
    assert result.rows == [{"close": "1.50"}]
    assert result.source == "mysql_mcp_fallback"
    assert compiler.generations == 0
    with pytest.raises(MysqlApprovalConflict):
        asyncio.run(service.approve(pending.mysql_approval.approval_id, "21", "again", "req-3"))
    assert len(client.calls) == 1


def test_reject_expire_and_tamper_do_not_execute(tmp_path) -> None:
    client = _Client()
    service, _compiler, clock = _service(tmp_path, _draft(_SELECT, {"symbol": "ACME"}), client)
    pending = asyncio.run(service.propose(_request()))
    assert pending.mysql_approval is not None
    approval_id = pending.mysql_approval.approval_id
    rejected = asyncio.run(service.reject(approval_id, "21", "No", "req-2"))
    assert rejected.status == "rejected"
    with pytest.raises(MysqlApprovalConflict):
        asyncio.run(service.approve(approval_id, "21", "too late", "req-3"))

    second = asyncio.run(service.propose(_request()))
    assert second.mysql_approval is not None
    clock.now = clock.now + timedelta(seconds=601)
    with pytest.raises(MysqlApprovalExpired):
        asyncio.run(service.approve(second.mysql_approval.approval_id, "21", "late", "req-4"))

    clock.now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    third = asyncio.run(service.propose(_request()))
    assert third.mysql_approval is not None
    connection = sqlite3.connect(tmp_path / "approvals.sqlite")
    connection.execute(
        "UPDATE mysql_approvals SET sql_text = sql_text || ' AND close = 9' WHERE approval_id = ?",
        (third.mysql_approval.approval_id,),
    )
    connection.commit()
    connection.close()
    with pytest.raises(MysqlPolicyError):
        asyncio.run(service.approve(third.mysql_approval.approval_id, "21", "changed", "req-5"))
    assert client.calls == []


def test_execution_errors_empty_rows_and_redaction(tmp_path) -> None:
    timeout = _Client(error=MysqlQueryTimeout("timeout", "The read-only query timed out."))
    service, _compiler, _clock = _service(tmp_path, _draft(_SELECT, {"symbol": "ACME"}), timeout)
    pending = asyncio.run(service.propose(_request()))
    assert pending.mysql_approval is not None
    with pytest.raises(MysqlQueryTimeout):
        asyncio.run(service.approve(pending.mysql_approval.approval_id, "21", "", "req-2"))

    down = _Client(error=MysqlMcpUnavailable("unavailable", "The MySQL MCP server is unavailable."))
    service, _compiler, _clock = _service(tmp_path, _draft(_SELECT, {"symbol": "ACME"}), down)
    pending = asyncio.run(service.propose(_request()))
    assert pending.mysql_approval is not None
    with pytest.raises(MysqlMcpUnavailable):
        asyncio.run(service.approve(pending.mysql_approval.approval_id, "21", "", "req-3"))

    empty = _Client(page=QueryPage(status="ok", columns=["close"], rows=[], row_count=0))
    service, compiler, _clock = _service(tmp_path, _draft(_SELECT, {"symbol": "ACME"}), empty)
    pending = asyncio.run(service.propose(_request()))
    assert pending.mysql_approval is not None
    result = asyncio.run(service.approve(pending.mysql_approval.approval_id, "21", "", "req-4"))
    assert "no rows" in result.answer
    assert compiler.generations == 0

    secret = "sk-" + ("a" * 24)
    leaked = _Client(
        page=QueryPage(
            status="ok",
            columns=["close"],
            rows=[{"close": secret}],
            row_count=1,
        )
    )
    service, compiler, _clock = _service(
        tmp_path,
        _draft(_SELECT, {"symbol": "ACME"}),
        leaked,
        text=f"The close is {secret}.",
    )
    pending = asyncio.run(service.propose(_request()))
    assert pending.mysql_approval is not None
    result = asyncio.run(service.approve(pending.mysql_approval.approval_id, "21", "", "req-5"))
    assert secret not in result.answer
    assert compiler.generations == 0
    assert result.rows[0]["close"] == "[redacted]"


def test_trace_redaction_drops_sql_and_tokens() -> None:
    request = _request()
    redacted = redact_fallback_inputs(
        {"request": request, "comment": "Bearer secret-token", "sql": _SELECT}
    )
    assert redacted == {"request_id": "req-1", "user_id": "21"}
    assert "secret-token" not in redacted.values()
    output = redact_fallback_output(
        AnalyticsAnswer(
            answer=_SELECT,
            intent="analytics",
            data=AnalyticsData(),
            status="approval_required",
        )
    )
    assert output == {"status": "approval_required", "intent": "analytics"}
    assert (
        bind_parameters(_USER_SELECT, {"requester_user_id": "999"}, "21")["requester_user_id"]
        == "21"
    )


def _tool_text(result: ClientToolResult) -> str:
    if len(result.content) == 0:
        return ""
    block = result.content[0]
    if isinstance(block, TextContent):
        return block.text
    return ""


def test_mcp_tool_is_mysql_query_and_rejects_insert() -> None:
    rows = _Rows([{"close": "1.50"}])
    server = build_mysql_server(_policy(), ReadOnlyGateway(rows, _LIMITS))

    async def _roundtrip() -> tuple[list[str], str]:
        async with Client(server) as client:
            tools = await client.list_tools()
            names = [tool.name for tool in tools]
            rejected = await client.call_tool(
                "mysql_query",
                {
                    "query": "INSERT INTO reporting.shared_daily_bars (close) VALUES (1)",
                    "params": [],
                },
                raise_on_error=False,
            )
            accepted = await client.call_tool(
                "mysql_query",
                {"query": _SELECT, "params": ["ACME"]},
                raise_on_error=False,
            )
        return names, _tool_text(rejected) + _tool_text(accepted)

    names, body = asyncio.run(_roundtrip())
    assert names == ["mysql_query"]
    assert '"status":"rejected"' in body
    assert '"status":"ok"' in body
    assert rows.statements == [] or "%s" in rows.statements[0]


def test_closed_session_keeps_the_query_page(monkeypatch: pytest.MonkeyPatch) -> None:
    page = QueryPage(status="ok", columns=["close"], rows=[{"close": "1.50"}], row_count=1)
    client = LangchainMysqlClient("http://127.0.0.1:8765/mcp", 5.0)
    monkeypatch.setattr(client, "_session", _closing_session)

    async def _ok(*_args: object) -> CallToolResult:
        text = page.model_dump_json()
        return CallToolResult(content=[TextContent(type="text", text=text)], isError=False)

    monkeypatch.setattr("app.mcp.client._invoke", _ok)
    result = asyncio.run(client.mysql_query("SELECT close FROM reporting.shared_daily_bars", []))
    assert result.status == "ok"
    assert result.row_count == 1


def test_session_failure_before_a_result_stays_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = LangchainMysqlClient("http://127.0.0.1:8765/mcp", 5.0)
    monkeypatch.setattr(client, "_session", _refused_session)
    with pytest.raises(MysqlMcpUnavailable):
        asyncio.run(client.mysql_query("SELECT close FROM reporting.shared_daily_bars", []))


def test_expected_sse_close_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    quiet_closed_streams()
    logger = logging.getLogger("mcp.server.streamable_http")
    with caplog.at_level(logging.ERROR, logger="mcp.server.streamable_http"):
        _log_close(logger, anyio.ClosedResourceError())
    assert "standalone SSE writer" not in caplog.text


def test_real_sse_writer_errors_stay_logged(caplog: pytest.LogCaptureFixture) -> None:
    quiet_closed_streams()
    logger = logging.getLogger("mcp.server.streamable_http")
    with caplog.at_level(logging.ERROR, logger="mcp.server.streamable_http"):
        _log_close(logger, RuntimeError("db down"))
    assert "db down" in caplog.text


def test_page_from_call_rejects_malformed_payloads() -> None:
    with pytest.raises(MysqlMalformedResponse):
        page_from_call(CallToolResult(content=[], isError=False))
    timeout = QueryPage(status="timeout").model_dump_json()
    with pytest.raises(MysqlQueryTimeout):
        page_from_call(
            CallToolResult(content=[TextContent(type="text", text=timeout)], isError=False)
        )


def test_django_success_does_not_call_mysql_and_a_gap_does() -> None:
    fallback = _Counting()
    assistant = _assistant([_sma()])
    assistant.mysql_fallback = fallback
    answer = asyncio.run(assistant.answer(_analytics("What is AAPL's last 20-day SMA?")))
    assert answer.status == "completed"
    assert fallback.calls == 0

    gap = _assistant([])
    gap.mysql_fallback = fallback
    pending = asyncio.run(gap.answer(_analytics("Show the volume indicator for AAPL")))
    assert pending.status == "approval_required"
    assert fallback.calls == 1


class _Counting:
    def __init__(self) -> None:
        self.calls = 0

    async def propose(self, request: FallbackRequest) -> AnalyticsAnswer:
        del request
        self.calls += 1
        return AnalyticsAnswer(
            answer="Review the SQL.",
            intent="analytics",
            data=AnalyticsData(),
            status="approval_required",
        )


class _Model:
    provider_name = "xai"
    model_id = "configured-model"

    def __init__(self, calls: list[SelectedToolCall]) -> None:
        self.calls = calls

    async def generate(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
    ) -> LLMResponse:
        del system_message, user_message, config
        return LLMResponse(
            text="The value is 1.",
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
        del system_message, user_message, config, schema
        raise RuntimeError("unused")

    async def complete_with_tools(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        tools: Sequence[type[BaseModel]],
    ) -> list[SelectedToolCall]:
        del system_message, user_message, config, tools
        return self.calls

    async def aclose(self) -> None:
        return None


def _sma() -> SelectedToolCall:
    return SelectedToolCall(
        name="get_moving_average",
        arguments={
            "instrument_symbol": "AAPL",
            "indicator": "sma",
            "timeframe": "1d",
            "window": 20,
        },
    )


def _assistant(calls: list[SelectedToolCall]) -> AnalyticsAssistant:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(("/portfolios/", "/exchanges/", "/instruments/")):
            return httpx.Response(200, json={"success": True, "data": {"count": 0, "results": []}})
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {"results": [{"timestamp": "2024-01-02T00:00:00Z", "sma": 1}]},
            },
        )

    client = DjangoClient("http://django.test/", transport=httpx.MockTransport(handler))
    pipeline = GuardrailPipeline(4000)
    return AnalyticsAssistant(
        _Model(calls),
        RateLimiter(10, 60),
        DjangoAnalyticsExecutor(client, AnalyticsToolCatalog(10), pipeline),
        AnalyticsReferenceLookup(None, pipeline),
        pipeline,
    )


class _ClosingSession:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_exc: object) -> bool:
        raise anyio.ClosedResourceError


class _RefusedSession:
    async def __aenter__(self) -> object:
        raise ConnectionError("refused")

    async def __aexit__(self, *_exc: object) -> bool:
        return False


def _closing_session() -> _ClosingSession:
    return _ClosingSession()


def _refused_session() -> _RefusedSession:
    return _RefusedSession()


def _log_close(logger: logging.Logger, exc: BaseException) -> None:
    try:
        raise exc
    except BaseException:
        logger.exception("Error in standalone SSE writer")


def _analytics(message: str) -> AnalyticsRequest:
    return AnalyticsRequest(
        message=message,
        conversation_id="conversation-id",
        config=_CONFIG,
        request_id="req-1",
        user_id="21",
        bearer_token="test-access-token",
    )
