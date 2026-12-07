import asyncio
import time
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import redis.asyncio as aioredis
from redis.exceptions import RedisError

from app.cache.metrics import CacheMetrics

_LOCK_PREFIX = "mda-ai:lock:"


class RedisCacheStore:
    """Short-lived JSON cache. Connection errors become misses."""

    enabled = True

    def __init__(self, client: aioredis.Redis, metrics: CacheMetrics, lock_seconds: int) -> None:
        self.metrics = metrics
        self._client = client
        self._lock_seconds = lock_seconds
        self._locks: dict[str, asyncio.Lock] = {}

    async def get(self, key: str) -> str:
        started = time.perf_counter()
        try:
            raw = await self._client.get(key)
        except (TimeoutError, OSError, RedisError):
            self.metrics.failure(time.perf_counter() - started)
            return ""
        if not isinstance(raw, str) or raw == "":
            self.metrics.record(time.perf_counter() - started, False)
            return ""
        self.metrics.record(time.perf_counter() - started, True)
        return raw

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        try:
            await self._client.set(key, value, ex=ttl_seconds)
        except (TimeoutError, OSError, RedisError):
            self.metrics.failures += 1

    async def delete(self, key: str) -> None:
        try:
            await self._client.delete(key)
        except (TimeoutError, OSError, RedisError):
            self.metrics.failures += 1

    def flight(self, key: str) -> AbstractAsyncContextManager[None]:
        return self._flight(key)

    async def aclose(self) -> None:
        await self._client.aclose()

    @asynccontextmanager
    async def _flight(self, key: str) -> AsyncGenerator[None]:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        async with lock:
            owned = await self._claim(key)
            try:
                yield
            finally:
                if owned:
                    await self.delete(f"{_LOCK_PREFIX}{key}")

    async def _claim(self, key: str) -> bool:
        try:
            claimed = await self._client.set(
                f"{_LOCK_PREFIX}{key}",
                "1",
                ex=self._lock_seconds,
                nx=True,
            )
        except (TimeoutError, OSError, RedisError):
            return True
        return bool(claimed)


def connect_redis(url: str, timeout_seconds: float) -> aioredis.Redis:
    return aioredis.Redis.from_url(
        url,
        socket_timeout=timeout_seconds,
        socket_connect_timeout=timeout_seconds,
        decode_responses=True,
    )
