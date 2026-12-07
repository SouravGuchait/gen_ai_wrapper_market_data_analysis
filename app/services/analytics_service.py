import json
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal, Protocol

from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field

from app.llm.exceptions import LocalRateLimitError
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMRequest, LLMResponse, SelectedToolCall
from app.mcp.ports import FallbackRequest, MysqlAnalyticsFallback
from app.prompts.analytics import ANALYTICS_EXPLAIN, ANALYTICS_TOOLS
from app.prompts.registry import render_prompt
from app.retrieval.access import PUBLIC_SCOPE
from app.retrieval.exceptions import RetrievalError
from app.retrieval.schemas import RetrievalRequest, RetrievedChunk
from app.schemas.analytics import AnalyticsAnswer, AnalyticsData, AnalyticsSeries
from app.security.pipeline import GuardrailPipeline
from app.services.llm_service import run_llm
from app.tools.django_analytics import DjangoAnalyticsExecutor, MetricFacts, ToolResult
from app.tools.errors import ToolRejected

logger = logging.getLogger(__name__)

_COMPARISON_LIMIT = 2
_MAX_METRIC_CALLS = 3
_REFERENCE_LIMIT = 4
_UNSUPPORTED = (
    "Volume, price-action, and statistical indicators are not available, "
    "and this service cannot run SQL."
)
_NO_GUIDE = "I could not find an approved analytics guide passage for that question."
_TOO_MANY = "Compare at most two instruments in one question."
_LAST_DAYS = re.compile(r"\blast\s+\d+\s+days\b", re.IGNORECASE)
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_RANGE_ASK = (
    "Stored candles and daily bars run from 4 months quater in YYYY-MM-DD format "
    "The last n calendar days before today sit outside that history, so there is nothing to load there. "
    "The n in a n-day SMA is the indicator window, not the calendar span. n can be any number of days between 1 and 30 days"
    "if n is not specified, ask for a range of dates inside the stored history"
    "Name one quarter inside the stored history, for example 2029-11-16 to 2030-02-15, "
    "and include the symbol and exchange. "
    "If you want every bar in that full quarter, name a shorter start and end inside it. "
    "I will then load the SMA, moving averages, and returns from Django."
)
_DAILY_METRICS = frozenset({"returns", "drawdown"})
_CANDLE_TOOLS = frozenset(
    {
        "get_candles",
        "get_moving_average",
        "get_volatility_indicators",
        "get_momentum_indicators",
    }
)


class ReferenceRetriever(Protocol):
    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]: ...


class ToolModel(Protocol):
    provider_name: str
    model_id: str

    async def generate(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
    ) -> LLMResponse: ...

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        schema: type[T],
    ) -> T: ...

    async def complete_with_tools(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        tools: Sequence[type[BaseModel]],
    ) -> list[SelectedToolCall]: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True)
class AnalyticsRequest:
    message: str
    config: GenerationConfig
    conversation_id: str = ""
    request_id: str = ""
    user_id: str = ""
    bearer_token: str = ""


@dataclass(frozen=True)
class ReferenceNotes:
    text: str
    sources: tuple[str, ...]


class AnalyticsReferenceLookup:
    def __init__(self, retriever: ReferenceRetriever | None, pipeline: GuardrailPipeline) -> None:
        self._retriever = retriever
        self._pipeline = pipeline

    @traceable(name="analytics_reference_lookup", run_type="retriever")
    async def lookup(self, query: str, request_id: str, user_id: str) -> ReferenceNotes:
        if self._retriever is None:
            return ReferenceNotes("", ())
        try:
            chunks = await self._retriever.retrieve(
                RetrievalRequest(
                    query=query,
                    access_scope=PUBLIC_SCOPE,
                    request_id=request_id,
                    user_id=user_id,
                )
            )
        except RetrievalError:
            logger.info(
                "analytics_reference_unavailable request_id=%s user_id=%s",
                request_id,
                user_id,
            )
            return ReferenceNotes("", ())
        return self._notes(chunks[:_REFERENCE_LIMIT])

    def _notes(self, chunks: list[RetrievedChunk]) -> ReferenceNotes:
        blocks: list[str] = []
        sources: list[str] = []
        for chunk in chunks:
            title = self._pipeline.public_source(chunk.source)
            if title not in sources:
                sources.append(title)
            blocks.append(self._pipeline.sandbox_reference(chunk.content).text)
        return ReferenceNotes("\n\n".join(blocks), tuple(sources))


def _redact_request(inputs: dict[str, object]) -> dict[str, object]:
    copied = dict(inputs)
    request = copied.get("request")
    if isinstance(request, AnalyticsRequest):
        copied["request"] = {
            "request_id": request.request_id,
            "user_id": request.user_id,
            "conversation_id": request.conversation_id,
        }
    copied.pop("bearer_token", None)
    return copied


class AnalyticsAssistant:
    """Select approved analytics tools, call Django, and explain the returned figures."""

    def __init__(
        self,
        provider: ToolModel,
        limiter: RateLimiter,
        executor: DjangoAnalyticsExecutor,
        references: AnalyticsReferenceLookup,
        pipeline: GuardrailPipeline,
    ) -> None:
        self._provider = provider
        self._limiter = limiter
        self._executor = executor
        self._references = references
        self._pipeline = pipeline
        self._portfolio_names: dict[str, str] = {}
        self.mysql_fallback: MysqlAnalyticsFallback | None = None

    @traceable(name="analytics_assistant", run_type="chain", process_inputs=_redact_request)
    async def answer(self, request: AnalyticsRequest) -> AnalyticsAnswer:
        message = self._pipeline.screen_input(request.message, request.request_id, request.user_id)
        if _asks_for_recent_calendar_span(message):
            return _direct(request, "analytics", "clarification_required", _RANGE_ASK)
        notes = await self._references.lookup(message, request.request_id, request.user_id)
        calls = await self._select(message, notes.text, request)
        return await self._finish(message, notes, calls, request)

    async def _select(
        self,
        message: str,
        reference: str,
        request: AnalyticsRequest,
    ) -> list[SelectedToolCall]:
        if not self._limiter.allow(request.user_id, time.monotonic()):
            logger.info(
                "analytics_throttled request_id=%s user_id=%s",
                request.request_id,
                request.user_id,
            )
            raise LocalRateLimitError("Too many LLM requests")
        notes = reference if reference != "" else "(none)"
        holdings = await self._executor.user_holdings(request.bearer_token)
        self._portfolio_names = holdings.names
        rendered = render_prompt(
            ANALYTICS_TOOLS,
            {"message": message, "reference": notes, "holdings": holdings.text},
        )
        calls = await self._provider.complete_with_tools(
            system_message=rendered.system_message,
            user_message=rendered.user_message,
            config=request.config,
            tools=self._executor.arg_models(),
        )
        logger.info(
            "analytics_tool_selection request_id=%s user_id=%s provider=%s model=%s tool_count=%d",
            request.request_id,
            request.user_id,
            self._provider.provider_name,
            self._provider.model_id,
            len(calls),
        )
        return calls

    async def _finish(
        self,
        message: str,
        notes: ReferenceNotes,
        calls: list[SelectedToolCall],
        request: AnalyticsRequest,
    ) -> AnalyticsAnswer:
        kept = _kept_calls(calls)
        if kept is None:
            return _direct(request, "unsupported", "unsupported", _TOO_MANY)
        if len(kept) == 0:
            return await self._without_tools(message, notes, request)
        return await self._execute(message, kept, request)

    async def _execute(
        self,
        message: str,
        calls: list[SelectedToolCall],
        request: AnalyticsRequest,
    ) -> AnalyticsAnswer:
        try:
            bound = [_bind_portfolio_name(call, self._portfolio_names) for call in calls]
            results = await self._run_calls(bound, request)
        except ToolRejected as exc:
            return _rejected(request, exc)
        return await self._explain(message, results, request)

    async def _without_tools(
        self,
        message: str,
        notes: ReferenceNotes,
        request: AnalyticsRequest,
    ) -> AnalyticsAnswer:
        if _unsupported_question(message):
            return await self._unsupported_answer(request, message)
        if notes.text == "":
            return _direct(request, "conceptual", "completed", _NO_GUIDE)
        payload = self._pipeline.sandbox_reference(notes.text).text
        answer = await self._explain_text(message, payload, request)
        return _direct(request, "conceptual", "completed", answer)

    async def _unsupported_answer(
        self,
        request: AnalyticsRequest,
        message: str,
    ) -> AnalyticsAnswer:
        fallback = self.mysql_fallback
        if fallback is None:
            return _direct(request, "unsupported", "unsupported", _UNSUPPORTED)
        return await fallback.propose(_fallback_request(request, message))

    async def _run_calls(
        self,
        calls: list[SelectedToolCall],
        request: AnalyticsRequest,
    ) -> list[ToolResult]:
        results: list[ToolResult] = []
        for call in calls:
            result = await self._executor.run(
                call,
                request.bearer_token,
                request.request_id,
                request.user_id,
            )
            opened = _opened_candles(call)
            if opened is not None and _observations(result.results) == 0:
                result = await self._executor.run(
                    opened,
                    request.bearer_token,
                    request.request_id,
                    request.user_id,
                )
            results.append(result)
        return results

    async def _explain(
        self,
        message: str,
        results: list[ToolResult],
        request: AnalyticsRequest,
    ) -> AnalyticsAnswer:
        names = self._portfolio_names
        notices = [
            text for text in (_missing_notice(item, names) for item in results) if text != ""
        ]
        if len(notices) == len(results):
            answer = " ".join(notices)
        elif _drawdown_only(results):
            answer = _drawdown_answer(results, names)
        else:
            payload = self._pipeline.sandbox_reference(_payload_json(results, names)).text
            answer = await self._explain_text(message, payload, request)
            if len(notices) > 0:
                answer = f"{' '.join(notices)} {answer}"
        intent = "analytics"
        if len(results) == _COMPARISON_LIMIT:
            intent = "comparison"
        return AnalyticsAnswer(
            conversation_id=request.conversation_id,
            answer=answer,
            intent=intent,
            data=_data_from(results, names),
            sources=[],
            status="completed",
        )

    async def _explain_text(self, message: str, payload: str, request: AnalyticsRequest) -> str:
        rendered = render_prompt(ANALYTICS_EXPLAIN, {"message": message, "payload": payload})
        result = await run_llm(
            self._provider,
            self._limiter,
            LLMRequest(
                message=rendered.user_message,
                system_message=rendered.system_message,
                config=request.config,
                request_id=request.request_id,
                user_id=request.user_id,
            ),
        )
        return self._pipeline.screen_output(result.text, request.request_id, request.user_id)


def _argument_text(call: SelectedToolCall, key: str) -> str:
    value = call.arguments.get(key, "")
    if type(value) is str:
        return value
    return ""


def _scope_key(call: SelectedToolCall) -> str:
    portfolio_id = _argument_text(call, "portfolio_id")
    if portfolio_id != "":
        return f"portfolio:{portfolio_id}"
    return f"symbol:{_argument_text(call, 'instrument_symbol')}"


def _kept_calls(calls: list[SelectedToolCall]) -> list[SelectedToolCall] | None:
    portfolio_calls = [call for call in calls if _argument_text(call, "portfolio_id") != ""]
    pool = portfolio_calls if len(portfolio_calls) > 0 else calls
    kept: list[SelectedToolCall] = []
    seen: set[str] = set()
    for call in pool:
        key = f"{call.name}:{_argument_text(call, 'indicator')}:{_scope_key(call)}"
        if key in seen:
            continue
        seen.add(key)
        kept.append(call)
        if len(kept) == _MAX_METRIC_CALLS:
            break
    if len({_scope_key(call) for call in kept}) > _COMPARISON_LIMIT:
        return None
    return kept


def _bind_portfolio_name(call: SelectedToolCall, names: dict[str, str]) -> SelectedToolCall:
    raw = _argument_text(call, "portfolio_id")
    if raw == "" or raw in names or len(names) == 0:
        return call
    matches = [
        portfolio_id for portfolio_id, name in names.items() if name.casefold() == raw.casefold()
    ]
    if len(matches) != 1:
        raise ToolRejected(
            "clarification_required",
            f"No portfolio named {raw} belongs to this account.",
        )
    arguments = dict(call.arguments)
    arguments["portfolio_id"] = matches[0]
    return SelectedToolCall(name=call.name, arguments=arguments)


def _opened_candles(call: SelectedToolCall) -> SelectedToolCall | None:
    if call.name not in _CANDLE_TOOLS or call.arguments.get("include_incomplete") is True:
        return None
    arguments = dict(call.arguments)
    arguments["include_incomplete"] = True
    return SelectedToolCall(name=call.name, arguments=arguments)


def _asks_for_recent_calendar_span(message: str) -> bool:
    return _LAST_DAYS.search(message) is not None and _ISO_DAY.search(message) is None


def _fallback_request(request: AnalyticsRequest, message: str) -> FallbackRequest:
    return FallbackRequest(
        message=message,
        config=request.config,
        conversation_id=request.conversation_id,
        request_id=request.request_id,
        user_id=request.user_id,
    )


def _unsupported_question(message: str) -> bool:
    lowered = f" {message.lower()} "
    markers = (
        " volume indicator",
        " price action",
        " price-action",
        " statistical indicator",
        " mysql",
        " sql ",
    )
    return any(marker in lowered for marker in markers)


def _rejected(request: AnalyticsRequest, exc: ToolRejected) -> AnalyticsAnswer:
    if exc.status == "clarification_required":
        return _direct(request, "analytics", "clarification_required", exc.answer)
    if exc.status == "unsupported":
        return _direct(request, "unsupported", "unsupported", exc.answer)
    return _direct(request, "analytics", "failed", exc.answer)


def _direct(
    request: AnalyticsRequest,
    intent: Literal["conceptual", "analytics", "comparison", "unsupported"],
    status: Literal["completed", "clarification_required", "unsupported", "failed"],
    answer: str,
) -> AnalyticsAnswer:
    return AnalyticsAnswer(
        conversation_id=request.conversation_id,
        answer=answer,
        intent=intent,
        data=AnalyticsData(),
        sources=[],
        status=status,
    )


def _data_from(results: list[ToolResult], names: dict[str, str]) -> AnalyticsData:
    if len(results) == 1:
        return _one(results[0], names)
    return AnalyticsData(metric="comparison", series=[_series(item, names) for item in results])


def _one(result: ToolResult, names: dict[str, str]) -> AnalyticsData:
    facts = result.facts
    return AnalyticsData(
        metric=facts.metric,
        instrument_symbol=facts.instrument_symbol,
        instrument_name=facts.instrument_name,
        instrument_id=facts.instrument_id,
        exchange_code=facts.exchange_code,
        portfolio_id=facts.portfolio_id,
        portfolio_name=_portfolio_name(facts.portfolio_id, names),
        timeframe=facts.timeframe,
        window=facts.window,
        return_type=facts.return_type,
        results=result.results,
        maximum_drawdown=result.maximum_drawdown,
    )


def _series(result: ToolResult, names: dict[str, str]) -> AnalyticsSeries:
    facts = result.facts
    return AnalyticsSeries(
        metric=facts.metric,
        instrument_symbol=facts.instrument_symbol,
        instrument_name=facts.instrument_name,
        instrument_id=facts.instrument_id,
        exchange_code=facts.exchange_code,
        portfolio_id=facts.portfolio_id,
        portfolio_name=_portfolio_name(facts.portfolio_id, names),
        timeframe=facts.timeframe,
        window=facts.window,
        return_type=facts.return_type,
        results=result.results,
        maximum_drawdown=result.maximum_drawdown,
    )


class _Availability(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    observation_count: int = 0


class _SeriesBody(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    results: list[dict[str, object]] = Field(default_factory=list)
    data_availability: _Availability | None = None


def _observations(rows: list[dict[str, object]]) -> int:
    if len(rows) == 0:
        return 0
    if not any("results" in row or "data_availability" in row for row in rows):
        return len(rows)
    total = 0
    for row in rows:
        parsed = _SeriesBody.model_validate(row)
        if parsed.data_availability is not None:
            total += parsed.data_availability.observation_count
        else:
            total += len(parsed.results)
    return total


def _portfolio_name(portfolio_id: str, names: dict[str, str]) -> str:
    if portfolio_id == "":
        return ""
    return names.get(portfolio_id, "")


def _missing_notice(result: ToolResult, names: dict[str, str]) -> str:
    if _observations(result.results) > 0:
        return ""
    return _missing_sentence(result.facts, names)


def _missing_sentence(facts: MetricFacts, names: dict[str, str]) -> str:
    subject = _subject(facts, names)
    if facts.metric in _DAILY_METRICS:
        return (
            f"No daily bars have been imported for {subject}, so {facts.metric} is not available."
        )
    if facts.timeframe == "":
        return f"No candle aggregation has been made for {subject}, so {facts.metric} is not available."
    kind = (
        "candles have been aggregated"
        if facts.metric == "candles"
        else "candle aggregation has been made"
    )
    tail = "." if facts.metric == "candles" else f", so {facts.metric} is not available."
    return f"No {facts.timeframe} {kind} for {subject}{tail}"


def _subject(facts: MetricFacts, names: dict[str, str]) -> str:
    if facts.instrument_symbol != "":
        name = facts.instrument_symbol
    elif facts.instrument_name != "":
        name = facts.instrument_name
    elif facts.instrument_id > 0:
        name = f"instrument {facts.instrument_id}"
    elif facts.portfolio_id != "":
        label = _portfolio_name(facts.portfolio_id, names)
        name = label if label != "" else "the requested portfolio"
    else:
        name = "the requested instrument"
    if facts.exchange_code == "":
        return name
    return f"{name} on {facts.exchange_code}"


class _DrawdownName(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    symbol: str = ""
    code: str = ""


class _DrawdownRange(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    start_date: str = ""
    end_date: str = ""


class _DrawdownRow(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    maximum_drawdown: float | None = None
    instrument: _DrawdownName = Field(default_factory=_DrawdownName)
    exchange: _DrawdownName = Field(default_factory=_DrawdownName)
    requested_range: _DrawdownRange = Field(default_factory=_DrawdownRange)


def _drawdown_only(results: Sequence[ToolResult]) -> bool:
    return len(results) > 0 and all(item.facts.metric == "drawdown" for item in results)


def _drawdown_answer(results: Sequence[ToolResult], names: dict[str, str]) -> str:
    lines: list[str] = []
    for item in results:
        portfolio = _portfolio_name(item.facts.portfolio_id, names)
        for row in item.results:
            lines.append(_drawdown_line(_DrawdownRow.model_validate(row), portfolio))
    quoted = [line for line in lines if line != ""]
    if len(quoted) == 0:
        return "Django did not return a maximum drawdown."
    return " ".join(quoted)


def _drawdown_line(row: _DrawdownRow, portfolio: str) -> str:
    if row.maximum_drawdown is None:
        return ""
    who = row.instrument.symbol
    if row.exchange.code != "":
        who = f"{who} on {row.exchange.code}".strip()
    if portfolio != "":
        who = f"{portfolio} {who}".strip()
    span = ""
    if row.requested_range.start_date != "" and row.requested_range.end_date != "":
        span = f" from {row.requested_range.start_date} to {row.requested_range.end_date}"
    value = row.maximum_drawdown
    return f"{who} maximum drawdown{span} is {_fraction(value)}, which is {_percent(value)}."


def _fraction(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _percent(value: float) -> str:
    text = f"{value * 100:.2f}".rstrip("0").rstrip(".")
    return f"{text}%"


def _payload_json(results: Sequence[ToolResult], names: dict[str, str]) -> str:
    body: list[dict[str, object]] = []
    for item in results:
        dumped = _series(item, names).model_dump()
        dumped.pop("portfolio_id", None)
        rows = dumped.get("results", [])
        if isinstance(rows, list):
            dumped["results"] = _trim_results(rows)
        body.append(dumped)
    return json.dumps(body)


class _Point(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="allow")

    value: float | None = None
    percent_k: float | None = None
    percent_d: float | None = None
    middle: float | None = None
    macd: float | None = None


def _trim_results(rows: list[object]) -> list[object]:
    trimmed: list[object] = []
    for row in rows:
        if not isinstance(row, dict):
            trimmed.append(row)
            continue
        trimmed.append(_trim_series(row))
    return trimmed


def _trim_series(row: dict[str, object]) -> dict[str, object]:
    points = row.get("results")
    if not isinstance(points, list) or len(points) <= _MAX_METRIC_CALLS:
        return row
    latest = _latest_point(points)
    copied = dict(row)
    copied["results"] = [] if latest is None else [latest]
    return copied


def _latest_point(points: list[object]) -> dict[str, object] | None:
    chosen: dict[str, object] | None = None
    for point in points:
        if not isinstance(point, dict):
            continue
        parsed = _Point.model_validate(point)
        if _point_has_value(parsed):
            chosen = point
    return chosen


def _point_has_value(point: _Point) -> bool:
    return (
        point.value is not None
        or point.percent_k is not None
        or point.percent_d is not None
        or point.middle is not None
        or point.macd is not None
    )
