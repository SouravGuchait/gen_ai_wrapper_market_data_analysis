import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import datetime, timedelta
from http import HTTPStatus
from typing import ClassVar, Literal, Protocol, Self

import httpx
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.clients.django import DjangoAPIError, DjangoClient
from app.llm.schemas import SelectedToolCall
from app.security.exceptions import GuardrailBlocked
from app.security.pipeline import GuardrailPipeline
from app.security.schemas import CODE_EXFILTRATION
from app.tools.errors import AnalyticsUpstreamError, ToolRejected
from app.tools.user_holdings import UserHoldings, load_user_holdings

logger = logging.getLogger(__name__)

_MAX_SPAN_DAYS = 3660
_MIN_WINDOW = 2
_UNSET_WINDOW = 0
_SINGLE_SCOPE = 1
_TIMEFRAMES = frozenset({"1m", "5m", "15m", "30m", "1h", "1d"})
_OVERVIEW_METRICS = frozenset(
    {
        "sma",
        "ema",
        "macd",
        "bollinger",
        "atr",
        "rsi",
        "stochastic",
        "returns",
        "drawdown",
    }
)
_CANDLE_METRICS = frozenset({"sma", "ema", "macd", "bollinger", "atr", "rsi", "stochastic"})
Timeframe = Literal["1m", "5m", "15m", "30m", "1h", "1d"]


@dataclass(frozen=True)
class MetricFacts:
    metric: str
    instrument_symbol: str = ""
    instrument_name: str = ""
    instrument_id: int = 0
    exchange_code: str = ""
    portfolio_id: str = ""
    timeframe: str = ""
    window: int = 0
    return_type: str = ""


@dataclass(frozen=True)
class ToolResult:
    facts: MetricFacts
    source_name: str
    results: list[dict[str, object]]
    maximum_drawdown: float = 0.0


class ScopeFields(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    instrument_id: int = Field(default=0, ge=0)
    instrument_symbol: str = Field(default="", max_length=64)
    instrument_name: str = Field(default="", max_length=128)
    exchange_code: str = Field(default="", max_length=32)
    portfolio_id: str = Field(default="", max_length=64)

    @model_validator(mode="after")
    def single_scope(self) -> Self:
        chosen = (
            self.instrument_id > 0,
            self.instrument_symbol.strip() != "",
            self.instrument_name.strip() != "",
            self.portfolio_id.strip() != "",
        )
        if sum(chosen) != _SINGLE_SCOPE:
            raise ValueError(
                "Provide exactly one of instrument_id, instrument_symbol, "
                "instrument_name, or portfolio_id"
            )
        self.instrument_symbol = self.instrument_symbol.strip()
        self.instrument_name = self.instrument_name.strip()
        self.exchange_code = self.exchange_code.strip()
        self.portfolio_id = self.portfolio_id.strip()
        return self


class CandlesInput(ScopeFields):
    """Read trade-derived candles. Django returns the rows."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", title="get_candles")

    timeframe: Timeframe
    start: str = ""
    end: str = ""

    @model_validator(mode="after")
    def bounds(self) -> Self:
        assert_aware_bounds(self.start, self.end)
        self.start = self.start.strip()
        self.end = self.end.strip()
        return self


class DailyReturnsInput(ScopeFields):
    """Read imported daily returns. Django calculates simple or log returns."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", title="get_daily_returns")

    return_type: Literal["simple", "log"] = "simple"
    start_date: str = ""
    end_date: str = ""

    @model_validator(mode="after")
    def bounds(self) -> Self:
        assert_calendar_bounds(self.start_date, self.end_date)
        self.start_date = self.start_date.strip()
        self.end_date = self.end_date.strip()
        return self


class MovingAverageInput(ScopeFields):
    """Read SMA, EMA, or MACD from trade-derived candles. Django calculates the series."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", title="get_moving_average")

    indicator: Literal["sma", "ema", "macd"]
    timeframe: Timeframe
    window: int = Field(default=20, ge=2, le=500)
    fast_period: int = Field(default=12, ge=2, le=500)
    slow_period: int = Field(default=26, ge=2, le=500)
    signal_period: int = Field(default=9, ge=2, le=500)
    include_incomplete: bool = False
    start: str = ""
    end: str = ""

    @model_validator(mode="after")
    def periods(self) -> Self:
        assert_aware_bounds(self.start, self.end)
        if self.indicator == "macd" and self.fast_period >= self.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        self.start = self.start.strip()
        self.end = self.end.strip()
        return self


class VolatilityInput(ScopeFields):
    """Read Bollinger Bands or ATR from trade-derived candles. Django calculates the series."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", title="get_volatility_indicators"
    )

    indicator: Literal["bollinger", "atr"]
    timeframe: Timeframe
    window: int = Field(default=0, ge=0, le=500)
    std_multiplier: float = Field(default=2.0, ge=0.1, le=5.0)
    include_incomplete: bool = False
    start: str = ""
    end: str = ""

    @model_validator(mode="after")
    def defaults(self) -> Self:
        assert_aware_bounds(self.start, self.end)
        if self.window == _UNSET_WINDOW and self.indicator == "atr":
            self.window = 14
        if self.window == _UNSET_WINDOW:
            self.window = 20
        if self.window < _MIN_WINDOW:
            raise ValueError("window must be from 2 through 500")
        self.start = self.start.strip()
        self.end = self.end.strip()
        return self


class MomentumInput(ScopeFields):
    """Read RSI or Stochastic from trade-derived candles. Django calculates the series."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", title="get_momentum_indicators")

    indicator: Literal["rsi", "stochastic"]
    timeframe: Timeframe
    window: int = Field(default=0, ge=0, le=500)
    signal_period: int = Field(default=3, ge=2, le=500)
    include_incomplete: bool = False
    start: str = ""
    end: str = ""

    @model_validator(mode="after")
    def defaults(self) -> Self:
        assert_aware_bounds(self.start, self.end)
        if self.window == _UNSET_WINDOW:
            self.window = 14
        if self.window < _MIN_WINDOW:
            raise ValueError("window must be from 2 through 500")
        self.start = self.start.strip()
        self.end = self.end.strip()
        return self


class DrawdownInput(ScopeFields):
    """Read imported daily drawdown. Django calculates the running series and maximum."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", title="get_drawdown")

    start_date: str = ""
    end_date: str = ""

    @model_validator(mode="after")
    def bounds(self) -> Self:
        assert_calendar_bounds(self.start_date, self.end_date)
        self.start_date = self.start_date.strip()
        self.end_date = self.end_date.strip()
        return self


class OverviewInput(ScopeFields):
    """Read a combined analytics overview. Django calculates every metric in the payload."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", title="get_analytics_overview")

    metrics: str = "sma,returns,drawdown"
    timeframe: str = ""
    window: int = Field(default=0, ge=0, le=500)
    return_type: str = ""
    include_incomplete: bool = False
    start: str = ""
    end: str = ""
    start_date: str = ""
    end_date: str = ""

    @model_validator(mode="after")
    def bounds(self) -> Self:
        self.metrics = normalize_metrics(self.metrics, self.timeframe)
        if self.timeframe != "" and self.timeframe not in _TIMEFRAMES:
            raise ValueError("timeframe is not supported")
        if self.window != _UNSET_WINDOW and self.window < _MIN_WINDOW:
            raise ValueError("window must be from 2 through 500")
        if self.return_type not in ("", "simple", "log"):
            raise ValueError("return_type must be simple or log")
        assert_aware_bounds(self.start, self.end)
        assert_calendar_bounds(self.start_date, self.end_date)
        self.start = self.start.strip()
        self.end = self.end.strip()
        self.start_date = self.start_date.strip()
        self.end_date = self.end_date.strip()
        return self


class AnalyticsTool(ABC):
    """One read-only Django analytics operation."""

    name: str
    description: str

    def __init__(self, timeout_seconds: float) -> None:
        self.timeout_seconds: float = timeout_seconds

    @abstractmethod
    def args_model(self) -> type[BaseModel]: ...

    @abstractmethod
    def endpoint(self, args: BaseModel) -> str: ...

    @abstractmethod
    def parameters(self, args: BaseModel) -> dict[str, str]: ...

    @abstractmethod
    def facts(self, args: BaseModel) -> MetricFacts: ...


class CandlesTool(AnalyticsTool):
    name = "get_candles"
    description = "Read trade-derived OHLCV candles from Django."

    def args_model(self) -> type[BaseModel]:
        return CandlesInput

    def endpoint(self, args: BaseModel) -> str:
        del args
        return "api/v1/analytics/candles/"

    def parameters(self, args: BaseModel) -> dict[str, str]:
        parsed = _as_model(args, CandlesInput)
        params = scope_params(parsed)
        params["timeframe"] = parsed.timeframe
        add_text(params, "start", parsed.start)
        add_text(params, "end", parsed.end)
        return params

    def facts(self, args: BaseModel) -> MetricFacts:
        parsed = _as_model(args, CandlesInput)
        return facts_for("candles", parsed, timeframe=parsed.timeframe)


class DailyReturnsTool(AnalyticsTool):
    name = "get_daily_returns"
    description = "Read simple or log returns from imported daily bars."

    def args_model(self) -> type[BaseModel]:
        return DailyReturnsInput

    def endpoint(self, args: BaseModel) -> str:
        del args
        return "api/v1/analytics/returns/"

    def parameters(self, args: BaseModel) -> dict[str, str]:
        parsed = _as_model(args, DailyReturnsInput)
        params = scope_params(parsed)
        params["return_type"] = parsed.return_type
        add_text(params, "start_date", parsed.start_date)
        add_text(params, "end_date", parsed.end_date)
        return params

    def facts(self, args: BaseModel) -> MetricFacts:
        parsed = _as_model(args, DailyReturnsInput)
        return facts_for("returns", parsed, return_type=parsed.return_type)


class MovingAverageTool(AnalyticsTool):
    name = "get_moving_average"
    description = "Read SMA, EMA, or MACD from trade-derived candles."

    def args_model(self) -> type[BaseModel]:
        return MovingAverageInput

    def endpoint(self, args: BaseModel) -> str:
        parsed = _as_model(args, MovingAverageInput)
        return f"api/v1/analytics/{parsed.indicator}/"

    def parameters(self, args: BaseModel) -> dict[str, str]:
        parsed = _as_model(args, MovingAverageInput)
        params = scope_params(parsed)
        params["timeframe"] = parsed.timeframe
        _moving_average_periods(params, parsed)
        add_text(params, "start", parsed.start)
        add_text(params, "end", parsed.end)
        return params

    def facts(self, args: BaseModel) -> MetricFacts:
        parsed = _as_model(args, MovingAverageInput)
        window = parsed.window
        if parsed.indicator == "macd":
            window = parsed.fast_period
        return facts_for(parsed.indicator, parsed, timeframe=parsed.timeframe, window=window)


class VolatilityTool(AnalyticsTool):
    name = "get_volatility_indicators"
    description = "Read Bollinger Bands or ATR from trade-derived candles."

    def args_model(self) -> type[BaseModel]:
        return VolatilityInput

    def endpoint(self, args: BaseModel) -> str:
        parsed = _as_model(args, VolatilityInput)
        return f"api/v1/analytics/{parsed.indicator}/"

    def parameters(self, args: BaseModel) -> dict[str, str]:
        parsed = _as_model(args, VolatilityInput)
        params = scope_params(parsed)
        params["timeframe"] = parsed.timeframe
        params["window"] = str(parsed.window)
        if parsed.indicator == "bollinger":
            params["std_multiplier"] = str(parsed.std_multiplier)
        _incomplete(params, parsed.include_incomplete)
        add_text(params, "start", parsed.start)
        add_text(params, "end", parsed.end)
        return params

    def facts(self, args: BaseModel) -> MetricFacts:
        parsed = _as_model(args, VolatilityInput)
        return facts_for(parsed.indicator, parsed, timeframe=parsed.timeframe, window=parsed.window)


class MomentumTool(AnalyticsTool):
    name = "get_momentum_indicators"
    description = "Read RSI or Stochastic from trade-derived candles."

    def args_model(self) -> type[BaseModel]:
        return MomentumInput

    def endpoint(self, args: BaseModel) -> str:
        parsed = _as_model(args, MomentumInput)
        return f"api/v1/analytics/{parsed.indicator}/"

    def parameters(self, args: BaseModel) -> dict[str, str]:
        parsed = _as_model(args, MomentumInput)
        params = scope_params(parsed)
        params["timeframe"] = parsed.timeframe
        params["window"] = str(parsed.window)
        if parsed.indicator == "stochastic":
            params["signal_period"] = str(parsed.signal_period)
        _incomplete(params, parsed.include_incomplete)
        add_text(params, "start", parsed.start)
        add_text(params, "end", parsed.end)
        return params

    def facts(self, args: BaseModel) -> MetricFacts:
        parsed = _as_model(args, MomentumInput)
        return facts_for(parsed.indicator, parsed, timeframe=parsed.timeframe, window=parsed.window)


class DrawdownTool(AnalyticsTool):
    name = "get_drawdown"
    description = "Read running drawdown and maximum drawdown from imported daily bars."

    def args_model(self) -> type[BaseModel]:
        return DrawdownInput

    def endpoint(self, args: BaseModel) -> str:
        del args
        return "api/v1/analytics/drawdown/"

    def parameters(self, args: BaseModel) -> dict[str, str]:
        parsed = _as_model(args, DrawdownInput)
        params = scope_params(parsed)
        add_text(params, "start_date", parsed.start_date)
        add_text(params, "end_date", parsed.end_date)
        return params

    def facts(self, args: BaseModel) -> MetricFacts:
        return facts_for("drawdown", _as_model(args, DrawdownInput))


class OverviewTool(AnalyticsTool):
    name = "get_analytics_overview"
    description = "Read a combined overview. Candle metrics and daily-bar metrics stay separate."

    def args_model(self) -> type[BaseModel]:
        return OverviewInput

    def endpoint(self, args: BaseModel) -> str:
        del args
        return "api/v1/analytics/overview/"

    def parameters(self, args: BaseModel) -> dict[str, str]:
        parsed = _as_model(args, OverviewInput)
        return _overview_params(parsed)

    def facts(self, args: BaseModel) -> MetricFacts:
        parsed = _as_model(args, OverviewInput)
        return facts_for("overview", parsed, timeframe=parsed.timeframe, window=parsed.window)


class AnalyticsToolCatalog:
    def __init__(self, timeout_seconds: float) -> None:
        tools = (
            CandlesTool(timeout_seconds),
            DailyReturnsTool(timeout_seconds),
            MovingAverageTool(timeout_seconds),
            VolatilityTool(timeout_seconds),
            MomentumTool(timeout_seconds),
            DrawdownTool(timeout_seconds),
            OverviewTool(timeout_seconds),
        )
        self._tools: dict[str, AnalyticsTool] = {tool.name: tool for tool in tools}
        self.timeout_seconds: float = timeout_seconds

    def arg_models(self) -> tuple[type[BaseModel], ...]:
        return tuple(tool.args_model() for tool in self._tools.values())

    def require(self, name: str) -> AnalyticsTool:
        tool = self._tools.get(name.strip())
        if tool is None:
            raise ToolRejected("unsupported", "That analytics tool is not available.")
        return tool


@dataclass(frozen=True)
class _ApprovedCall:
    tool: AnalyticsTool
    args: BaseModel
    facts: MetricFacts
    bearer_token: str
    request_id: str
    user_id: str


def _drop_token(inputs: dict[str, object]) -> dict[str, object]:
    hidden = dict(inputs)
    hidden.pop("bearer_token", None)
    return hidden


class AnalyticsPageCache(Protocol):
    def key(self, user_id: str, call: SelectedToolCall) -> str: ...

    def flight(self, key: str) -> AbstractAsyncContextManager[None]: ...

    async def read(self, key: str, user_id: str) -> ToolResult | None: ...

    async def write(self, key: str, user_id: str, result: ToolResult, compute_ms: int) -> None: ...


class DjangoAnalyticsExecutor:
    """Validate one tool call and perform the matching Django GET."""

    def __init__(
        self,
        client: DjangoClient,
        catalog: AnalyticsToolCatalog,
        pipeline: GuardrailPipeline,
        response_cache: AnalyticsPageCache | None = None,
    ) -> None:
        self._client = client
        self._catalog = catalog
        self._pipeline = pipeline
        self._response_cache = response_cache

    def arg_models(self) -> tuple[type[BaseModel], ...]:
        return self._catalog.arg_models()

    async def user_holdings(self, bearer_token: str) -> UserHoldings:
        return await load_user_holdings(self._client, bearer_token)

    @traceable(name="django_analytics_tool", run_type="tool", process_inputs=_drop_token)
    async def run(
        self,
        call: SelectedToolCall,
        bearer_token: str,
        request_id: str,
        user_id: str,
    ) -> ToolResult:
        self._approve(call.name, request_id, user_id)
        tool = self._catalog.require(call.name)
        args = _parse_args(tool, call)
        facts = tool.facts(args)
        self._approve(facts.metric, request_id, user_id)
        approved = _ApprovedCall(tool, args, facts, bearer_token, request_id, user_id)
        return await self._fetch(approved)

    def _approve(self, name: str, request_id: str, user_id: str) -> None:
        verdict = self._pipeline.check_tool_name(name, request_id, user_id)
        if not verdict.allowed:
            raise GuardrailBlocked(verdict.threat_category or CODE_EXFILTRATION)

    async def _fetch(self, approved: _ApprovedCall) -> ToolResult:
        cache = self._response_cache
        if cache is None:
            return await self._live(approved)
        call = SelectedToolCall(name=approved.tool.name, arguments=_cache_arguments(approved.args))
        key = cache.key(approved.user_id, call)
        async with cache.flight(key):
            return await self._cached(cache, key, approved)

    async def _cached(
        self,
        cache: AnalyticsPageCache,
        key: str,
        approved: _ApprovedCall,
    ) -> ToolResult:
        cached = await cache.read(key, approved.user_id)
        if cached is not None:
            return cached
        started = time.perf_counter()
        result = await self._live(approved)
        elapsed = int((time.perf_counter() - started) * 1000)
        await cache.write(key, approved.user_id, result, elapsed)
        return result

    async def _live(self, approved: _ApprovedCall) -> ToolResult:
        path = approved.tool.endpoint(approved.args)
        params = approved.tool.parameters(approved.args)
        started = time.perf_counter()
        response = await self._read(path, params, approved.bearer_token)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        page = accepted_page(response)
        _trace_tool(approved.tool.name, elapsed_ms, "completed")
        logger.info(
            "analytics_tool request_id=%s user_id=%s tool=%s endpoint=%s duration_ms=%d status=%s",
            approved.request_id,
            approved.user_id,
            approved.tool.name,
            path,
            elapsed_ms,
            response.status_code,
        )
        return ToolResult(
            facts=approved.facts,
            source_name=f"GET /{path}",
            results=page.results,
            maximum_drawdown=page.maximum_drawdown or 0.0,
        )

    async def _read(
        self,
        path: str,
        params: Mapping[str, str],
        bearer_token: str,
    ) -> httpx.Response:
        try:
            return await self._client.read(
                path,
                headers={
                    "Authorization": f"Bearer {bearer_token}",
                    "Accept": "application/json",
                },
                params=params,
            )
        except DjangoAPIError as exc:
            raise transport_error(exc) from exc


def _cache_arguments(args: BaseModel) -> dict[str, str | int | float | bool]:
    values: dict[str, str | int | float | bool] = {}
    for key, value in args.model_dump().items():
        if isinstance(value, str | int | float | bool):
            values[str(key)] = value
    return values


class DjangoEnvelope(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    success: bool = False
    data: object | None = None


class PageData(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="allow")

    results: list[dict[str, object]] = Field(default_factory=list)
    maximum_drawdown: float | None = None


def assert_aware_bounds(start: str, end: str) -> None:
    start_at = _optional_aware(start.strip())
    end_at = _optional_aware(end.strip())
    if start_at is None or end_at is None:
        return
    if end_at < start_at:
        raise ValueError("end must be on or after start")
    if end_at - start_at > timedelta(days=_MAX_SPAN_DAYS):
        raise ValueError("date span must be 3660 days or less")


def assert_calendar_bounds(start_date: str, end_date: str) -> None:
    start_on = _optional_date(start_date.strip())
    end_on = _optional_date(end_date.strip())
    if start_on is None or end_on is None:
        return
    if end_on < start_on:
        raise ValueError("end_date must be on or after start_date")
    if (end_on - start_on).days > _MAX_SPAN_DAYS:
        raise ValueError("date span must be 3660 days or less")


def normalize_metrics(metrics: str, timeframe: str) -> str:
    parts = [part.strip() for part in metrics.split(",") if part.strip() != ""]
    if len(parts) == 0:
        raise ValueError("metrics must name at least one indicator")
    if any(part not in _OVERVIEW_METRICS for part in parts):
        raise ValueError("metrics include an unsupported indicator")
    if any(part in _CANDLE_METRICS for part in parts) and timeframe.strip() == "":
        raise ValueError("timeframe is required for candle metrics")
    return ",".join(parts)


def scope_params(scope: ScopeFields) -> dict[str, str]:
    params: dict[str, str] = {}
    if scope.instrument_id > 0:
        params["instrument_id"] = str(scope.instrument_id)
    if scope.instrument_symbol != "":
        params["instrument_symbol"] = scope.instrument_symbol
    if scope.instrument_name != "":
        params["instrument_name"] = scope.instrument_name
    if scope.portfolio_id != "":
        params["portfolio_id"] = scope.portfolio_id
    if scope.exchange_code != "":
        params["exchange_code"] = scope.exchange_code
    return params


def add_text(params: dict[str, str], key: str, value: str) -> None:
    if value != "":
        params[key] = value


def facts_for(
    metric: str,
    scope: ScopeFields,
    timeframe: str = "",
    window: int = 0,
    return_type: str = "",
) -> MetricFacts:
    return MetricFacts(
        metric=metric,
        instrument_symbol=scope.instrument_symbol,
        instrument_name=scope.instrument_name,
        instrument_id=scope.instrument_id,
        exchange_code=scope.exchange_code,
        portfolio_id=scope.portfolio_id,
        timeframe=timeframe,
        window=window,
        return_type=return_type,
    )


def accepted_page(response: httpx.Response) -> PageData:
    raise_for_analytics_status(response)
    return parsed_page(response.content)


def raise_for_analytics_status(response: httpx.Response) -> None:
    status = response.status_code
    if status < HTTPStatus.BAD_REQUEST:
        return
    if status == HTTPStatus.BAD_REQUEST:
        _raise_bad_request(response.content)
    auth_message = _auth_message(status)
    if auth_message != "":
        raise AnalyticsUpstreamError(status, auth_message)
    if status >= HTTPStatus.INTERNAL_SERVER_ERROR:
        raise AnalyticsUpstreamError(
            HTTPStatus.SERVICE_UNAVAILABLE, "Django analytics is unavailable"
        )
    raise AnalyticsUpstreamError(
        HTTPStatus.BAD_GATEWAY, "Django returned an unexpected analytics response"
    )


def parsed_page(content: bytes) -> PageData:
    try:
        envelope = DjangoEnvelope.model_validate_json(content)
    except ValidationError as exc:
        raise AnalyticsUpstreamError(
            HTTPStatus.BAD_GATEWAY, "Django returned an invalid analytics response"
        ) from exc
    if not envelope.success:
        raise AnalyticsUpstreamError(
            HTTPStatus.BAD_GATEWAY, "Django returned an invalid analytics response"
        )
    if envelope.data is None:
        return PageData()
    if isinstance(envelope.data, list):
        return PageData(results=_dict_rows(envelope.data))
    return _page_from_object(envelope.data)


def transport_error(exc: DjangoAPIError) -> AnalyticsUpstreamError:
    text = str(exc)
    if "timed out" in text:
        return AnalyticsUpstreamError(
            HTTPStatus.GATEWAY_TIMEOUT, "Django analytics request timed out"
        )
    if "size limit" in text:
        return AnalyticsUpstreamError(
            HTTPStatus.BAD_GATEWAY, "Django analytics response was too large"
        )
    return AnalyticsUpstreamError(HTTPStatus.SERVICE_UNAVAILABLE, "Django analytics is unavailable")


def _moving_average_periods(params: dict[str, str], parsed: MovingAverageInput) -> None:
    if parsed.indicator == "macd":
        params["fast_period"] = str(parsed.fast_period)
        params["slow_period"] = str(parsed.slow_period)
        params["signal_period"] = str(parsed.signal_period)
    else:
        params["window"] = str(parsed.window)
    _incomplete(params, parsed.include_incomplete)


def _overview_params(parsed: OverviewInput) -> dict[str, str]:
    params = scope_params(parsed)
    params["metrics"] = parsed.metrics
    add_text(params, "timeframe", parsed.timeframe)
    add_text(params, "return_type", parsed.return_type)
    if parsed.window >= _MIN_WINDOW:
        params["window"] = str(parsed.window)
    _incomplete(params, parsed.include_incomplete)
    add_text(params, "start", parsed.start)
    add_text(params, "end", parsed.end)
    add_text(params, "start_date", parsed.start_date)
    add_text(params, "end_date", parsed.end_date)
    return params


def _incomplete(params: dict[str, str], include_incomplete: bool) -> None:
    if include_incomplete:
        params["include_incomplete"] = "true"


def _as_model[T: BaseModel](args: BaseModel, schema: type[T]) -> T:
    if isinstance(args, schema):
        return args
    raise ToolRejected("failed", "Analytics tool arguments did not match the approved schema.")


def _parse_args(tool: AnalyticsTool, call: SelectedToolCall) -> BaseModel:
    try:
        return tool.args_model().model_validate(call.arguments)
    except ValidationError as exc:
        raise ToolRejected(
            "failed",
            "The analytics request was missing a required field or used an invalid value.",
        ) from exc


def _optional_aware(value: str) -> datetime | None:
    if value == "":
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("start and end must be timezone-aware ISO-8601 datetimes") from exc
    if parsed.tzinfo is None:
        raise ValueError("start and end must be timezone-aware ISO-8601 datetimes")
    return parsed


def _optional_date(value: str) -> datetime | None:
    if value == "":
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("start_date and end_date must be YYYY-MM-DD") from exc


def _auth_message(status: int) -> str:
    if status == HTTPStatus.UNAUTHORIZED:
        return "Django rejected the access token"
    if status == HTTPStatus.FORBIDDEN:
        return "Django refused this analytics query"
    return ""


def _raise_bad_request(content: bytes) -> None:
    lowered = content.lower()
    if b"ambigu" in lowered or b"exchange_code" in lowered:
        raise ToolRejected(
            "clarification_required",
            "That symbol is listed on more than one exchange. Provide an exchange_code.",
        )
    raise ToolRejected(
        "failed",
        "Query Rejected. Check the instrument, exchange, and dates.",
    )


def _page_from_object(data: object) -> PageData:
    try:
        page = PageData.model_validate(data)
    except ValidationError as exc:
        raise AnalyticsUpstreamError(
            HTTPStatus.BAD_GATEWAY, "Django returned an invalid analytics response"
        ) from exc
    if "results" not in page.model_fields_set and page.model_extra:
        return PageData(results=[dict(page.model_extra)], maximum_drawdown=page.maximum_drawdown)
    return page


def _dict_rows(rows: list[object]) -> list[dict[str, object]]:
    parsed: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise AnalyticsUpstreamError(
                HTTPStatus.BAD_GATEWAY, "Django returned an invalid analytics response"
            )
        parsed.append(dict(row))
    return parsed


def _trace_tool(name: str, duration_ms: int, status: str) -> None:
    run_tree = get_current_run_tree()
    if run_tree is None:
        return
    run_tree.metadata["tool_name"] = name
    run_tree.metadata["duration_ms"] = duration_ms
    run_tree.metadata["tool_status"] = status
