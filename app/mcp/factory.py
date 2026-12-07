from fastapi import Request

from app.api.dependencies import get_llm_provider, get_llm_rate_limiter
from app.core.config import Settings, get_settings
from app.mcp.catalog import load_catalog
from app.mcp.client import LangchainMysqlClient
from app.mcp.limits import QueryLimits
from app.mcp.service import MysqlFallbackService, MysqlRuntime, utc_now
from app.mcp.store import ApprovalStore
from app.mcp.validator import SqlPolicy


def query_limits(settings: Settings) -> QueryLimits:
    return QueryLimits(
        max_query_chars=settings.mysql_mcp_max_query_chars,
        max_joins=settings.mysql_mcp_max_joins,
        max_rows=settings.mysql_mcp_max_rows,
        max_response_bytes=settings.mysql_mcp_max_response_bytes,
        timeout_seconds=settings.mysql_mcp_query_timeout_seconds,
    )


def open_mysql_fallback(request: Request) -> MysqlFallbackService | None:
    current = getattr(request.app.state, "mysql_fallback", None)
    if isinstance(current, MysqlFallbackService):
        return current
    settings = get_settings()
    if not settings.mysql_mcp_enabled:
        return None
    service = MysqlFallbackService(_runtime(settings, request))
    request.app.state.mysql_fallback = service
    return service


def _runtime(settings: Settings, request: Request) -> MysqlRuntime:
    limits = query_limits(settings)
    catalog = load_catalog(settings.mysql_mcp_approved_schema)
    return MysqlRuntime(
        compiler=get_llm_provider(request),
        limiter=get_llm_rate_limiter(request),
        catalog=catalog,
        policy=SqlPolicy(catalog, limits),
        store=ApprovalStore(settings.mysql_mcp_approval_db_path),
        client=LangchainMysqlClient(
            settings.mysql_mcp_url, settings.mysql_mcp_query_timeout_seconds
        ),
        clock=utc_now,
        database=settings.mysql_mcp_database,
        ttl_seconds=settings.mysql_mcp_approval_ttl_seconds,
        row_limit=settings.mysql_mcp_max_rows,
    )
