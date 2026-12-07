import sqlglot
from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from sqlglot import exp
from sqlglot.errors import ParseError

from app.mcp.exceptions import (
    MysqlConnectionFailed,
    MysqlFallbackError,
    MysqlPolicyError,
    MysqlQueryTimeout,
)
from app.mcp.gateway import ReadOnlyGateway
from app.mcp.validator import SqlPolicy
from app.schemas.mysql import QueryPage

_DESCRIPTION = (
    "Execute one validated read-only SELECT. "
    "query is the SQL text using :name placeholders. "
    "params is the ordered list of bound values. "
    "Credentials and database introspection are not accepted."
)
_OWNER_PARAMETER = "requester_user_id"
_INVALID = "The SQL could not be parsed."


def build_mysql_server(policy: SqlPolicy, gateway: ReadOnlyGateway) -> FastMCP:
    """Restricted FastMCP server. The only tool is the documented mysql_query."""
    server = FastMCP("mysql-readonly")

    async def mysql_query(query: str, params: list[str]) -> str:
        return await safe_mysql_query(query, params, policy, gateway)

    server.tool(
        name="mysql_query",
        description=_DESCRIPTION,
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False),
    )(mysql_query)
    return server


async def safe_mysql_query(
    query: str,
    params: list[str],
    policy: SqlPolicy,
    gateway: ReadOnlyGateway,
) -> str:
    try:
        page = await run_mysql_query(query, params, policy, gateway)
    except MysqlQueryTimeout:
        page = QueryPage(status="timeout")
    except MysqlConnectionFailed:
        page = QueryPage(status="unavailable")
    except MysqlPolicyError as exc:
        page = QueryPage(status="rejected", reason=exc.code)
    except MysqlFallbackError:
        page = QueryPage(status="failed")
    return page.model_dump_json()


async def run_mysql_query(
    query: str,
    params: list[str],
    policy: SqlPolicy,
    gateway: ReadOnlyGateway,
) -> QueryPage:
    mapped = parameter_map(query, params)
    user_id = mapped.get(_OWNER_PARAMETER, "")
    verdict = policy.validate(query, mapped, user_id)
    if not verdict.accepted:
        raise MysqlPolicyError(verdict.code, verdict.reason)
    return await gateway.fetch_page(query, params)


def parameter_map(sql: str, params: list[str]) -> dict[str, str]:
    names = _placeholder_names(sql)
    if len(names) != len(params):
        raise MysqlPolicyError("invalid_sql", _INVALID)
    mapped: dict[str, str] = {}
    for name, value in zip(names, params, strict=True):
        current = mapped.get(name)
        if current is not None and current != value:
            raise MysqlPolicyError("invalid_sql", _INVALID)
        mapped[name] = value
    return mapped


def _placeholder_names(sql: str) -> list[str]:
    try:
        tree = sqlglot.parse_one(sql, read="mysql")
    except ParseError as exc:
        raise MysqlPolicyError("invalid_sql", _INVALID) from exc
    return [node.name for node in tree.find_all(exp.Placeholder)]
