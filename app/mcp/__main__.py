from app.core.config import Settings, get_settings
from app.mcp.catalog import load_catalog
from app.mcp.factory import query_limits
from app.mcp.gateway import AiomysqlConnector, MysqlAccount, ReadOnlyGateway
from app.mcp.server import build_mysql_server
from app.mcp.stream_log import quiet_closed_streams
from app.mcp.validator import SqlPolicy


def main() -> None:
    quiet_closed_streams()
    settings = get_settings()
    server = build_mysql_server(_policy(settings), _gateway(settings))
    server.run(
        transport="streamable-http",
        host=settings.mysql_mcp_listen_host,
        port=settings.mysql_mcp_listen_port,
        show_banner=False,
    )


def _policy(settings: Settings) -> SqlPolicy:
    return SqlPolicy(load_catalog(settings.mysql_mcp_approved_schema), query_limits(settings))


def _gateway(settings: Settings) -> ReadOnlyGateway:
    account = MysqlAccount(
        host=settings.mysql_mcp_host,
        port=settings.mysql_mcp_port,
        user=settings.mysql_mcp_user,
        password=settings.mysql_mcp_password,
        database=settings.mysql_mcp_database,
        timeout_seconds=settings.mysql_mcp_query_timeout_seconds,
    )
    return ReadOnlyGateway(AiomysqlConnector(account), query_limits(settings))


if __name__ == "__main__":
    main()
