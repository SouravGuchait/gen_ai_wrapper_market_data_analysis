import json
import time
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError
from redis.exceptions import RedisError

from app.cache.keys import cache_key
from app.cache.metrics import CacheMetrics
from app.cache.protocol import CacheStore
from app.clients.django import DjangoClient
from app.core.config import Settings
from app.llm.schemas import SelectedToolCall
from app.security.pipeline import GuardrailPipeline
from app.tools.django_analytics import (
    AnalyticsToolCatalog,
    DjangoAnalyticsExecutor,
    MetricFacts,
    ToolResult,
)


class StoredAnalytics(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    user_id: str
    stored_at: float
    metric: str = ""
    instrument_symbol: str = ""
    instrument_name: str = ""
    instrument_id: int = 0
    exchange_code: str = ""
    portfolio_id: str = ""
    timeframe: str = ""
    window: int = 0
    return_type: str = ""
    results_json: str = "[]"
    maximum_drawdown: float = 0
    source_name: str = ""
    compute_ms: int = 0


class AnalyticsResponseCache:
    """Django analytics JSON with a freshness check. Stale market values are not returned."""

    def __init__(
        self,
        store: CacheStore,
        metrics: CacheMetrics,
        ttl_seconds: int,
        version: str,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._store = store
        self._metrics = metrics
        self._ttl_seconds = ttl_seconds
        self._version = version
        self._clock = clock

    def key(self, user_id: str, call: SelectedToolCall) -> str:
        arguments = json.dumps(call.arguments, sort_keys=True, separators=(",", ":"))
        return cache_key(
            "analytics",
            {
                "user_id": user_id,
                "tool": call.name,
                "arguments": arguments,
                "version": self._version,
            },
        )

    async def read(self, key: str, user_id: str) -> ToolResult | None:
        stored = _parse_analytics(await self._load(key))
        reason = _rejection(stored, user_id, self._clock(), self._ttl_seconds)
        if reason == "blocked":
            self._metrics.blocked += 1
        if reason == "stale":
            self._metrics.stale += 1
            await self._store.delete(key)
        if stored is None or reason != "":
            return None
        self._metrics.time_saved_ms += stored.compute_ms
        return _tool_result(stored)

    async def write(self, key: str, user_id: str, result: ToolResult, compute_ms: int) -> None:
        stored = _stored_analytics(user_id, result, compute_ms, self._clock())
        try:
            await self._store.set(key, stored.model_dump_json(), self._ttl_seconds)
        except (TimeoutError, OSError, RedisError):
            return

    def flight(self, key: str) -> AbstractAsyncContextManager[None]:
        return self._store.flight(key)

    async def _load(self, key: str) -> str:
        try:
            return await self._store.get(key)
        except (TimeoutError, OSError, RedisError):
            return ""


def build_executor(
    client: DjangoClient,
    settings: Settings,
    pipeline: GuardrailPipeline,
    store: CacheStore,
    metrics: CacheMetrics,
) -> DjangoAnalyticsExecutor:
    catalog = AnalyticsToolCatalog(settings.django_timeout_seconds)
    if not store.enabled:
        return DjangoAnalyticsExecutor(client, catalog, pipeline)
    cache = AnalyticsResponseCache(
        store,
        metrics,
        settings.cache_analytics_ttl_seconds,
        settings.cache_analytics_version,
    )
    return DjangoAnalyticsExecutor(client, catalog, pipeline, cache)


def _rejection(
    stored: StoredAnalytics | None,
    user_id: str,
    now: float,
    ttl_seconds: int,
) -> str:
    reason = ""
    if stored is None:
        reason = "miss"
    elif stored.user_id != user_id:
        reason = "blocked"
    elif now - stored.stored_at > ttl_seconds:
        reason = "stale"
    return reason


def _parse_analytics(raw: str) -> StoredAnalytics | None:
    try:
        return StoredAnalytics.model_validate_json(raw)
    except ValidationError:
        return None


def _stored_analytics(
    user_id: str,
    result: ToolResult,
    compute_ms: int,
    stored_at: float,
) -> StoredAnalytics:
    facts = result.facts
    return StoredAnalytics(
        user_id=user_id,
        stored_at=stored_at,
        metric=facts.metric,
        instrument_symbol=facts.instrument_symbol,
        instrument_name=facts.instrument_name,
        instrument_id=facts.instrument_id,
        exchange_code=facts.exchange_code,
        portfolio_id=facts.portfolio_id,
        timeframe=facts.timeframe,
        window=facts.window,
        return_type=facts.return_type,
        results_json=json.dumps(result.results),
        maximum_drawdown=result.maximum_drawdown,
        source_name=result.source_name,
        compute_ms=compute_ms,
    )


def _tool_result(stored: StoredAnalytics) -> ToolResult:
    return ToolResult(
        facts=MetricFacts(
            metric=stored.metric,
            instrument_symbol=stored.instrument_symbol,
            instrument_name=stored.instrument_name,
            instrument_id=stored.instrument_id,
            exchange_code=stored.exchange_code,
            portfolio_id=stored.portfolio_id,
            timeframe=stored.timeframe,
            window=stored.window,
            return_type=stored.return_type,
        ),
        source_name=stored.source_name,
        results=_rows(stored.results_json),
        maximum_drawdown=stored.maximum_drawdown,
    )


def _rows(raw: str) -> list[dict[str, object]]:
    parsed: object = json.loads(raw)
    if not isinstance(parsed, list):
        return []
    rows: list[dict[str, object]] = []
    for item in parsed:
        if isinstance(item, dict):
            rows.append({str(key): value for key, value in item.items()})
    return rows
