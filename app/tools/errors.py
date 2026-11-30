class AnalyticsUpstreamError(Exception):
    """Django analytics failed. The message is safe to return over HTTP."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code: int = status_code
        self.message: str = message


class ToolRejected(Exception):
    """The tool call is not executed. status is a response-contract value."""

    def __init__(self, status: str, answer: str) -> None:
        super().__init__(answer)
        self.status: str = status
        self.answer: str = answer
