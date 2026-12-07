import json
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from app.schemas.mysql import QueryPage
from app.security.secret_scan import redact_exposed_text


@dataclass(frozen=True)
class QueryLimits:
    max_query_chars: int
    max_joins: int
    max_rows: int
    max_response_bytes: int
    timeout_seconds: float


def cell_text(value: object) -> str | None:
    if value is None or isinstance(value, str):
        return _string_cell(value)
    return _scalar_text(value)


def bound_page(rows: list[dict[str, str | None]], max_rows: int, max_bytes: int) -> QueryPage:
    truncated = len(rows) > max_rows
    kept = rows[:max_rows]
    byte_limited = False
    while len(kept) > 0 and _size(kept) > max_bytes:
        kept = kept[:-1]
        byte_limited = True
    columns = list(kept[0]) if len(kept) > 0 else []
    return QueryPage(
        status="ok",
        columns=columns,
        rows=kept,
        row_count=len(kept),
        truncated=truncated,
        byte_limited=byte_limited,
    )


def redact_row(row: dict[str, str | None]) -> dict[str, str | None]:
    cleaned: dict[str, str | None] = {}
    for key, value in row.items():
        cleaned[key] = None if value is None else redact_exposed_text(value)
    return cleaned


def _string_cell(value: object) -> str | None:
    if isinstance(value, str):
        return value
    return None


def _scalar_text(value: object) -> str:
    if isinstance(value, bool | int | float | Decimal):
        return _number_text(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    return "[redacted]"


def _number_text(value: bool | int | float | Decimal) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    rendered = value if isinstance(value, Decimal) else Decimal(str(value))
    return format(rendered, "f")


def _size(rows: list[dict[str, str | None]]) -> int:
    return len(json.dumps(rows).encode("utf-8"))
