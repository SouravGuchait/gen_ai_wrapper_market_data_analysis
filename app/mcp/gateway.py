import asyncio
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import aiomysql
from pydantic import SecretStr

from app.mcp.exceptions import MysqlConnectionFailed, MysqlMalformedResponse, MysqlQueryTimeout
from app.mcp.limits import QueryLimits, bound_page, cell_text, redact_row
from app.mcp.validator import bound_params, driver_statement
from app.schemas.mysql import QueryPage


class RowConnector(Protocol):
    async def fetch(
        self,
        statement: str,
        params: list[str],
        row_cap: int,
    ) -> list[dict[str, object]]: ...


class ReadOnlyGateway:
    """Runs one already validated statement and enforces row and byte caps."""

    def __init__(self, connector: RowConnector, limits: QueryLimits) -> None:
        self._connector = connector
        self._limits = limits

    async def fetch_page(self, sql: str, params: list[str]) -> QueryPage:
        statement = driver_statement(sql)
        started = time.perf_counter()
        raw = await self._fetch(statement, params)
        rows = [redact_row(_normalize(item)) for item in raw]
        page = bound_page(rows, self._limits.max_rows, self._limits.max_response_bytes)
        duration_ms = int((time.perf_counter() - started) * 1000)
        return page.model_copy(update={"duration_ms": duration_ms})

    async def _fetch(self, statement: str, params: list[str]) -> list[dict[str, object]]:
        try:
            return await asyncio.wait_for(
                self._connector.fetch(statement, params, self._limits.max_rows + 1),
                timeout=self._limits.timeout_seconds,
            )
        except TimeoutError as exc:
            raise MysqlQueryTimeout("timeout", "The read-only query timed out.") from exc


@dataclass(frozen=True)
class MysqlAccount:
    host: str
    port: int
    user: str
    password: SecretStr
    database: str
    timeout_seconds: float


class AiomysqlConnector:
    """Dedicated read-only account. Django's application credentials are never used."""

    def __init__(self, account: MysqlAccount) -> None:
        self._account = account

    async def fetch(
        self,
        statement: str,
        params: list[str],
        row_cap: int,
    ) -> list[dict[str, object]]:
        account = self._account
        if account.host == "" or account.user == "" or account.database == "":
            raise MysqlConnectionFailed("connection", "The read-only database connection failed.")
        connection = await self._connect()
        try:
            return await self._read(connection, statement, params, row_cap)
        finally:
            connection.close()

    async def _connect(self) -> aiomysql.Connection:
        account = self._account
        try:
            return await aiomysql.connect(
                host=account.host,
                port=account.port,
                user=account.user,
                password=account.password.get_secret_value(),
                db=account.database,
                autocommit=True,
                connect_timeout=account.timeout_seconds,
                init_command="SET SESSION TRANSACTION READ ONLY",
            )
        except aiomysql.Error as exc:
            raise MysqlConnectionFailed(
                "connection",
                "The read-only database connection failed.",
            ) from exc

    async def _read(
        self,
        connection: aiomysql.Connection,
        statement: str,
        params: list[str],
        row_cap: int,
    ) -> list[dict[str, object]]:
        try:
            cursor = await connection.cursor(aiomysql.DictCursor)
            await cursor.execute(statement, params)
            fetched = await cursor.fetchmany(row_cap)
            await cursor.close()
        except aiomysql.Error as exc:
            raise MysqlConnectionFailed(
                "connection",
                "The read-only database connection failed.",
            ) from exc
        return _rows(fetched)


def ordered_params(sql: str, parameters: dict[str, str]) -> list[str]:
    try:
        return bound_params(sql, parameters)
    except KeyError as exc:
        raise MysqlMalformedResponse(
            "malformed",
            "The MySQL MCP server returned an invalid response.",
        ) from exc


def _normalize(row: Mapping[str, object]) -> dict[str, str | None]:
    return {key: cell_text(value) for key, value in row.items()}


def _rows(fetched: object) -> list[dict[str, object]]:
    if not isinstance(fetched, list):
        raise MysqlMalformedResponse("malformed", "The database result was malformed.")
    rows: list[dict[str, object]] = []
    for item in fetched:
        rows.append(_one_row(item))
    return rows


def _one_row(item: object) -> dict[str, object]:
    if not isinstance(item, dict):
        raise MysqlMalformedResponse("malformed", "The database result was malformed.")
    row: dict[str, object] = {}
    for key, value in item.items():
        if isinstance(key, str):
            row[key] = value
    return row
