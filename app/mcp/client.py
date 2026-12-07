from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import ClassVar, Protocol

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StreamableHttpConnection
from mcp.types import CallToolResult, ListToolsResult, TextContent
from pydantic import BaseModel, ConfigDict, Field

from app.mcp.exceptions import (
    MysqlFallbackError,
    MysqlMalformedResponse,
    MysqlMcpUnavailable,
    MysqlPolicyError,
    MysqlQueryTimeout,
)
from app.schemas.mysql import QueryPage

_UNAVAILABLE = "The MySQL MCP server is unavailable."
_MALFORMED = "The MySQL MCP server returned an invalid response."


class _ToolSchema(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    properties: dict[str, object] = Field(default_factory=dict)


class _McpSession(Protocol):
    async def list_tools(self) -> ListToolsResult: ...

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, str | list[str]] | None = None,
        read_timeout_seconds: timedelta | None = None,
    ) -> CallToolResult: ...


class LangchainMysqlClient:
    """Calls the documented mysql_query tool through langchain-mcp-adapters.

    The model never receives this tool. FastAPI calls it only after approval.
    """

    def __init__(self, url: str, timeout_seconds: float) -> None:
        self._url = url
        self._timeout = timeout_seconds

    async def mysql_query(self, query: str, params: list[str]) -> QueryPage:
        if self._url == "":
            raise MysqlMcpUnavailable("unavailable", _UNAVAILABLE)
        return page_from_call(await self._call(query, params))

    async def _call(self, query: str, params: list[str]) -> CallToolResult:
        caught: CallToolResult | None = None
        try:
            async with self._session() as session:
                caught = await _invoke(session, query, params, self._timeout)
        except MysqlFallbackError:
            raise
        except Exception as exc:
            return _kept_call(caught, exc)
        return _required_call(caught)

    @asynccontextmanager
    async def _session(self) -> AsyncGenerator[_McpSession]:
        connection: StreamableHttpConnection = {
            "transport": "streamable_http",
            "url": self._url,
            "timeout": self._timeout,
        }
        client = MultiServerMCPClient({"mysql": connection})
        async with client.session("mysql") as session:
            yield session


def _kept_call(caught: CallToolResult | None, exc: Exception) -> CallToolResult:
    if caught is not None:
        return caught
    raise MysqlMcpUnavailable("unavailable", _UNAVAILABLE) from exc


def _required_call(caught: CallToolResult | None) -> CallToolResult:
    if caught is None:
        raise MysqlMcpUnavailable("unavailable", _UNAVAILABLE)
    return caught


async def _invoke(
    session: _McpSession,
    query: str,
    params: list[str],
    timeout_seconds: float,
) -> CallToolResult:
    listed = await session.list_tools()
    _require_mysql_query(listed)
    return await session.call_tool(
        "mysql_query",
        {"query": query, "params": params},
        read_timeout_seconds=timedelta(seconds=timeout_seconds),
    )


def page_from_call(result: CallToolResult) -> QueryPage:
    if result.isError:
        raise MysqlMalformedResponse("malformed", _MALFORMED)
    page = QueryPage.model_validate_json(_text(result))
    if page.status == "ok":
        return page
    raise _status_error(page)


def _require_mysql_query(listed: ListToolsResult) -> None:
    for tool in listed.tools:
        if tool.name != "mysql_query":
            continue
        properties = _ToolSchema.model_validate(tool.inputSchema).properties
        if "query" in properties and "params" in properties:
            return
        raise MysqlMalformedResponse("malformed", _MALFORMED)
    raise MysqlMcpUnavailable("unavailable", _UNAVAILABLE)


def _text(result: CallToolResult) -> str:
    parts = [block.text for block in result.content if isinstance(block, TextContent)]
    if len(parts) != 1 or parts[0].strip() == "":
        raise MysqlMalformedResponse("malformed", _MALFORMED)
    return parts[0]


def _status_error(page: QueryPage) -> MysqlFallbackError:
    if page.status == "timeout":
        return MysqlQueryTimeout("timeout", "The read-only query timed out.")
    return _other_status(page.status)


def _other_status(status: str) -> MysqlFallbackError:
    if status == "rejected":
        return MysqlPolicyError("policy", "The query was rejected by the read-only SQL policy.")
    if status == "unavailable":
        return MysqlMcpUnavailable("unavailable", _UNAVAILABLE)
    return MysqlMalformedResponse("malformed", _MALFORMED)
