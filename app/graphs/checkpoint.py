from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from langgraph.checkpoint.redis.aio import AsyncRedisSaver


class RedisCheckpointStore:
    """Open the Redis saver for `market_data_analysis-redis` via `REDIS_URL`."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url

    def require_url(self) -> str:
        if self._redis_url.strip() == "":
            raise RuntimeError("REDIS_URL is required for graph checkpoints")
        return self._redis_url

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[AsyncRedisSaver]:
        async with open_redis_saver(self.require_url()) as saver:
            yield saver


@asynccontextmanager
async def open_redis_saver(redis_url: str) -> AsyncGenerator[AsyncRedisSaver]:
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        await saver.asetup()
        yield saver
