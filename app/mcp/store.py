import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

from app.schemas.mysql import ApprovalRecord, ApprovalStatus

_CREATE = """
CREATE TABLE IF NOT EXISTS mysql_approvals (
    approval_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    sql_text TEXT NOT NULL,
    parameters_json TEXT NOT NULL,
    database_name TEXT NOT NULL,
    views_json TEXT NOT NULL,
    scope TEXT NOT NULL,
    row_limit INTEGER NOT NULL,
    django_gap TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    decision_comment TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL,
    limited INTEGER NOT NULL
)
"""


@dataclass(frozen=True)
class Decision:
    approval_id: str
    user_id: str
    expected: ApprovalStatus
    status: ApprovalStatus
    comment: str


class ApprovalStore:
    """Durable approval rows. Redis is not the history of a query the user must approve."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._ready = False

    def create(self, record: ApprovalRecord) -> None:
        with self._lock, self._connect() as connection:
            self._ensure(connection)
            connection.execute(_INSERT, _insert_values(record))

    def get_owned(self, approval_id: str, user_id: str) -> ApprovalRecord | None:
        with self._lock, self._connect() as connection:
            self._ensure(connection)
            row = connection.execute(_SELECT, (approval_id, user_id)).fetchone()
        if row is None:
            return None
        return _record(row)

    def decide(self, decision: Decision) -> bool:
        with self._lock, self._connect() as connection:
            self._ensure(connection)
            cursor = connection.execute(_TRANSITION, _decision_values(decision))
            return cursor.rowcount == 1

    def finish(self, record: ApprovalRecord) -> bool:
        with self._lock, self._connect() as connection:
            self._ensure(connection)
            cursor = connection.execute(_FINISH, _finish_values(record))
            return cursor.rowcount == 1

    def _connect(self) -> sqlite3.Connection:
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._path, timeout=5)
        connection.row_factory = sqlite3.Row
        return connection

    def _ensure(self, connection: sqlite3.Connection) -> None:
        if self._ready:
            return
        connection.execute(_CREATE)
        self._ready = True


_INSERT = """
INSERT INTO mysql_approvals (
    approval_id, request_id, user_id, question, sql_text, parameters_json,
    database_name, views_json, scope, row_limit, django_gap, payload_hash,
    status, created_at, expires_at, decision_comment, row_count, duration_ms, limited
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_SELECT = """
SELECT approval_id, request_id, user_id, question, sql_text, parameters_json,
       database_name, views_json, scope, row_limit, django_gap, payload_hash,
       status, created_at, expires_at, decision_comment, row_count, duration_ms, limited
FROM mysql_approvals
WHERE approval_id = ? AND user_id = ?
"""
_TRANSITION = """
UPDATE mysql_approvals
SET status = ?, decision_comment = ?
WHERE approval_id = ? AND user_id = ? AND status = ?
"""


def _decision_values(decision: Decision) -> tuple[str, str, str, str, str]:
    return (
        decision.status,
        decision.comment,
        decision.approval_id,
        decision.user_id,
        decision.expected,
    )


_FINISH = """
UPDATE mysql_approvals
SET status = ?, decision_comment = ?, row_count = ?, duration_ms = ?, limited = ?
WHERE approval_id = ? AND user_id = ? AND status = 'approved'
"""


def _insert_values(record: ApprovalRecord) -> tuple[object, ...]:
    return (
        record.approval_id,
        record.request_id,
        record.user_id,
        record.question,
        record.sql,
        json.dumps(record.parameters, sort_keys=True),
        record.database,
        json.dumps(record.views),
        record.scope,
        record.row_limit,
        record.django_gap,
        record.payload_hash,
        record.status,
        record.created_at,
        record.expires_at,
        record.decision_comment,
        record.row_count,
        record.duration_ms,
        int(record.limited),
    )


def _finish_values(record: ApprovalRecord) -> tuple[object, ...]:
    return (
        record.status,
        record.decision_comment,
        record.row_count,
        record.duration_ms,
        int(record.limited),
        record.approval_id,
        record.user_id,
    )


def _record(row: sqlite3.Row) -> ApprovalRecord:
    parameters = json.loads(row["parameters_json"])
    views = json.loads(row["views_json"])
    return ApprovalRecord(
        approval_id=str(row["approval_id"]),
        request_id=str(row["request_id"]),
        user_id=str(row["user_id"]),
        question=str(row["question"]),
        sql=str(row["sql_text"]),
        parameters=_string_map(parameters),
        database=str(row["database_name"]),
        views=_string_list(views),
        scope=str(row["scope"]),
        row_limit=int(row["row_limit"]),
        django_gap=str(row["django_gap"]),
        payload_hash=str(row["payload_hash"]),
        status=_status(str(row["status"])),
        created_at=str(row["created_at"]),
        expires_at=str(row["expires_at"]),
        decision_comment=str(row["decision_comment"]),
        row_count=int(row["row_count"]),
        duration_ms=int(row["duration_ms"]),
        limited=bool(row["limited"]),
    )


def _string_map(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, str] = {}
    for key, item in value.items():
        if isinstance(key, str) and isinstance(item, str):
            cleaned[key] = item
    return cleaned


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


_STATUSES: dict[str, ApprovalStatus] = {
    "pending": "pending",
    "approved": "approved",
    "rejected": "rejected",
    "expired": "expired",
    "executed": "executed",
    "failed": "failed",
}


def _status(value: str) -> ApprovalStatus:
    found = _STATUSES.get(value)
    if found is None:
        return "failed"
    return found
