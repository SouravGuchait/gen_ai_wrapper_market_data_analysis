"""Portfolios belonging to the caller identified by the bearer token."""

from dataclasses import dataclass
from http import HTTPStatus
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.clients.django import DjangoAPIError, DjangoClient

_UNAVAILABLE = "The authenticated user's portfolios could not be loaded."
_NONE = "The authenticated user has no portfolios."
_PAGE_SIZE = "100"


@dataclass(frozen=True)
class UserHoldings:
    text: str
    names: dict[str, str]


class _Exchange(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    code: str = ""


class _Instrument(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    symbol: str = ""
    name: str = ""
    asset_class: str = ""
    exchange: _Exchange = Field(default_factory=_Exchange)


class _Membership(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    instrument: _Instrument = Field(default_factory=_Instrument)
    exchange: _Exchange = Field(default_factory=_Exchange)
    is_active: bool = True


class _Portfolio(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    id: str = ""
    name: str = ""
    instruments: list[_Membership] = Field(default_factory=list)


class _Page(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    results: list[_Portfolio] = Field(default_factory=list)


class _Envelope(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    success: bool = False
    data: _Page | None = None


class _ListedExchange(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    code: str = ""
    name: str = ""
    timezone: str = ""


class _ListedInstrument(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    symbol: str = ""
    name: str = ""
    asset_class: str = ""
    exchange: _Exchange = Field(default_factory=_Exchange)


class _ExchangePage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    results: list[_ListedExchange] = Field(default_factory=list)


class _InstrumentPage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    results: list[_ListedInstrument] = Field(default_factory=list)


class _ExchangeEnvelope(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    success: bool = False
    data: _ExchangePage | None = None


class _InstrumentEnvelope(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    success: bool = False
    data: _InstrumentPage | None = None


def format_holdings(portfolios: list[_Portfolio]) -> str:
    lines: list[str] = []
    for portfolio in portfolios:
        if portfolio.name == "" and portfolio.id == "":
            continue
        listed = [text for text in (_member(item) for item in portfolio.instruments) if text != ""]
        body = ", ".join(listed) if len(listed) > 0 else "no instruments"
        label = portfolio.name if portfolio.name != "" else portfolio.id
        lines.append(f"{label}: {body}")
    if len(lines) == 0:
        return _NONE
    return "\n".join(lines)


def _member(item: _Membership) -> str:
    code = item.exchange.code if item.exchange.code != "" else item.instrument.exchange.code
    listed = ""
    if item.is_active and item.instrument.symbol != "":
        listed = item.instrument.symbol
        if code != "":
            listed = f"{item.instrument.symbol} on {code}"
    if listed != "" and item.instrument.asset_class != "":
        listed = f"{listed}, {item.instrument.asset_class}"
    return listed


async def load_user_holdings(client: DjangoClient, bearer_token: str) -> UserHoldings:
    """Read portfolios, then exchanges, then instruments, before any analytics call."""
    portfolio_body = await _body(client, bearer_token, "api/v1/portfolios/")
    holdings = _parsed(portfolio_body)
    exchange_body = await _body(client, bearer_token, "api/v1/exchanges/")
    instrument_body = await _body(client, bearer_token, "api/v1/instruments/")
    catalog = f"Exchanges:\n{_exchange_lines(exchange_body)}\nInstruments:\n{_instrument_lines(instrument_body)}"
    return UserHoldings(f"{holdings.text}\n{catalog}", holdings.names)


async def _body(client: DjangoClient, bearer_token: str, path: str) -> bytes:
    try:
        response = await client.read(
            path,
            headers={"Authorization": f"Bearer {bearer_token}", "Accept": "application/json"},
            params={"page_size": _PAGE_SIZE},
        )
    except DjangoAPIError:
        return b""
    if response.status_code != HTTPStatus.OK:
        return b""
    return response.content


def _parsed(content: bytes) -> UserHoldings:
    envelope = _read_envelope(content)
    if envelope is None:
        return UserHoldings(_UNAVAILABLE, {})
    if not envelope.success or envelope.data is None:
        return UserHoldings(_NONE, {})
    portfolios = envelope.data.results
    return UserHoldings(format_holdings(portfolios), _names(portfolios))


def _read_envelope(content: bytes) -> _Envelope | None:
    parsed: _Envelope | None = None
    if content != b"":
        try:
            parsed = _Envelope.model_validate_json(content)
        except ValidationError:
            parsed = None
    return parsed


def _exchange_lines(content: bytes) -> str:
    rows = _exchange_rows(content)
    if rows is None:
        return "could not be loaded"
    lines = [f"{row.code}, {row.name}, {row.timezone}" for row in rows if row.code != ""]
    if len(lines) == 0:
        return "(none)"
    return "\n".join(lines)


def _exchange_rows(content: bytes) -> list[_ListedExchange] | None:
    rows: list[_ListedExchange] | None = None
    if content != b"":
        try:
            envelope = _ExchangeEnvelope.model_validate_json(content)
        except ValidationError:
            envelope = _ExchangeEnvelope()
        if envelope.success and envelope.data is not None:
            rows = envelope.data.results
    return rows


def _instrument_lines(content: bytes) -> str:
    rows = _instrument_rows(content)
    if rows is None:
        return "could not be loaded"
    listed = [line for line in (_instrument_line(row) for row in rows) if line != ""]
    if len(listed) == 0:
        return "(none)"
    return "\n".join(listed)


def _instrument_rows(content: bytes) -> list[_ListedInstrument] | None:
    rows: list[_ListedInstrument] | None = None
    if content != b"":
        try:
            envelope = _InstrumentEnvelope.model_validate_json(content)
        except ValidationError:
            envelope = _InstrumentEnvelope()
        if envelope.success and envelope.data is not None:
            rows = envelope.data.results
    return rows


def _instrument_line(row: _ListedInstrument) -> str:
    if row.symbol == "":
        return ""
    return f"{row.symbol}, {row.name}, {row.asset_class}, {row.exchange.code}"


def _names(portfolios: list[_Portfolio]) -> dict[str, str]:
    found: dict[str, str] = {}
    for portfolio in portfolios:
        if portfolio.id != "" and portfolio.name != "":
            found[portfolio.id] = portfolio.name
    return found
