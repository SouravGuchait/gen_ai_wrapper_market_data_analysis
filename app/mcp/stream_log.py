import logging

import anyio

_SSE_CLOSE = "Error in standalone SSE writer"
_TRANSPORT_LOGGER = "mcp.server.streamable_http"


class ClosedStreamFilter(logging.Filter):
    """Drops the expected streamable-HTTP close after the client ends the session."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not _closed_sse_writer(record)


def quiet_closed_streams() -> None:
    logging.getLogger(_TRANSPORT_LOGGER).addFilter(ClosedStreamFilter())


def _closed_sse_writer(record: logging.LogRecord) -> bool:
    if record.getMessage() != _SSE_CLOSE or record.exc_info is None:
        return False
    return isinstance(record.exc_info[1], anyio.ClosedResourceError)
