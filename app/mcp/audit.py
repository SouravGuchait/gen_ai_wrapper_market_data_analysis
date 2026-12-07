import logging

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class AuditEvent(BaseModel):
    request_id: str
    approval_id: str
    user_id: str
    query_hash: str
    approved_sql_hash: str
    views: str
    decision: str
    duration_ms: int
    row_count: int
    status: str


def write_audit(event: AuditEvent) -> None:
    logger.info(
        "mysql_mcp_audit request_id=%s approval_id=%s user_id=%s query_hash=%s "
        "approved_sql_hash=%s views=%s decision=%s duration_ms=%d row_count=%d status=%s",
        event.request_id,
        event.approval_id,
        event.user_id,
        event.query_hash,
        event.approved_sql_hash,
        event.views,
        event.decision,
        event.duration_ms,
        event.row_count,
        event.status,
    )
