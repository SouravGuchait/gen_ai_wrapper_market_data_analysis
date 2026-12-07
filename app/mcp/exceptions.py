class MysqlFallbackError(Exception):
    """Safe failure for the read-only MySQL fallback. The message is shown to clients."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class MysqlApprovalNotFound(MysqlFallbackError):
    pass


class MysqlApprovalExpired(MysqlFallbackError):
    pass


class MysqlApprovalConflict(MysqlFallbackError):
    pass


class MysqlPolicyError(MysqlFallbackError):
    pass


class MysqlQueryTimeout(MysqlFallbackError):
    pass


class MysqlMcpUnavailable(MysqlFallbackError):
    pass


class MysqlMalformedResponse(MysqlFallbackError):
    pass


class MysqlConnectionFailed(MysqlFallbackError):
    pass
