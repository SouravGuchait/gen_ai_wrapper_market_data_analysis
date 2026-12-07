from app.mcp.exceptions import (
    MysqlApprovalConflict,
    MysqlApprovalExpired,
    MysqlApprovalNotFound,
    MysqlConnectionFailed,
    MysqlFallbackError,
    MysqlMalformedResponse,
    MysqlMcpUnavailable,
    MysqlPolicyError,
    MysqlQueryTimeout,
)

_MESSAGES = {
    MysqlApprovalNotFound: (404, "Approval request not found."),
    MysqlApprovalExpired: (409, "The approval request has expired."),
    MysqlApprovalConflict: (409, "The approval request was already decided."),
    MysqlPolicyError: (400, "The query was rejected by the read-only SQL policy."),
    MysqlQueryTimeout: (504, "The read-only query timed out."),
    MysqlMcpUnavailable: (503, "The MySQL MCP server is unavailable."),
    MysqlConnectionFailed: (503, "The read-only database connection failed."),
    MysqlMalformedResponse: (502, "The MySQL MCP server returned an invalid response."),
}


def mysql_http_error(exc: MysqlFallbackError) -> tuple[int, str]:
    for kind, mapped in _MESSAGES.items():
        if isinstance(exc, kind):
            return mapped
    return 400, "The MySQL fallback request was rejected."
