import asyncio
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from app.cache.metrics import CacheMetrics


class NullCacheStore:
    """Cache is off. Reads miss and writes are ignored."""

    enabled = False

    def __init__(self, metrics: CacheMetrics) -> None:
        self.metrics = metrics

    async def get(self, key: str) -> str:
        del key
        return ""

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        del key, value, ttl_seconds

    async def delete(self, key: str) -> None:
        del key

    def flight(self, key: str) -> AbstractAsyncContextManager[None]:
        return _open()

    async def aclose(self) -> None:
        return None


class MemoryCacheStore:
    """Process-local store used by tests and as the single-flight reference."""

    enabled = True

    def __init__(self, metrics: CacheMetrics, clock: Callable[[], float] = time.time) -> None:
        self.metrics = metrics
        self._clock = clock
        self._values: dict[str, tuple[str, float]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def get(self, key: str) -> str:
        started = time.perf_counter()
        item = self._values.get(key)
        if item is None or item[1] <= self._clock():
            self._values.pop(key, None)
            self.metrics.record(time.perf_counter() - started, False)
            return ""
        self.metrics.record(time.perf_counter() - started, True)
        return item[0]

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._values[key] = (value, self._clock() + ttl_seconds)

    async def delete(self, key: str) -> None:
        self._values.pop(key, None)

    def flight(self, key: str) -> AbstractAsyncContextManager[None]:
        return self._flight(key)

    async def aclose(self) -> None:
        self._values.clear()

    @asynccontextmanager
    async def _flight(self, key: str) -> AsyncGenerator[None]:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        async with lock:
            yield


class FailingCacheStore:
    """Raises on every read so callers can prove the assistant still answers."""

    enabled = True

    def __init__(self, metrics: CacheMetrics, error_type: type[Exception]) -> None:
        self.metrics = metrics
        self._error_type = error_type
        self._locks: dict[str, asyncio.Lock] = {}

    async def get(self, key: str) -> str:
        del key
        started = time.perf_counter()
        self.metrics.failure(time.perf_counter() - started)
        raise self._error_type("cache unavailable")

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        del key, value, ttl_seconds
        raise self._error_type("cache unavailable")

    async def delete(self, key: str) -> None:
        del key

    def flight(self, key: str) -> AbstractAsyncContextManager[None]:
        return self._flight(key)

    async def aclose(self) -> None:
        return None

    @asynccontextmanager
    async def _flight(self, key: str) -> AsyncGenerator[None]:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        async with lock:
            yield


@asynccontextmanager
async def _open() -> AsyncGenerator[None]:
    yield
