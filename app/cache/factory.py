from fastapi import Request

from app.cache.memory import FailingCacheStore, MemoryCacheStore, NullCacheStore
from app.cache.metrics import CacheMetrics
from app.cache.protocol import CacheStore
from app.cache.redis_store import RedisCacheStore, connect_redis
from app.core.config import Settings

_STORES = (NullCacheStore, RedisCacheStore, MemoryCacheStore, FailingCacheStore)


def open_cache(settings: Settings) -> tuple[CacheStore, CacheMetrics]:
    metrics = CacheMetrics()
    if not settings.cache_enabled or settings.redis_cache_url.strip() == "":
        return NullCacheStore(metrics), metrics
    client = connect_redis(settings.redis_cache_url, settings.cache_timeout_seconds)
    store = RedisCacheStore(client, metrics, settings.cache_lock_seconds)
    return store, metrics


def load_cache(request: Request) -> tuple[CacheStore, CacheMetrics]:
    metrics = getattr(request.app.state, "cache_metrics", None)
    if not isinstance(metrics, CacheMetrics):
        metrics = CacheMetrics()
    store = getattr(request.app.state, "cache_store", None)
    if isinstance(store, _STORES):
        return store, metrics
    return NullCacheStore(metrics), metrics
