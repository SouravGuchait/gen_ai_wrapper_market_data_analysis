from contextlib import AbstractAsyncContextManager
from typing import Protocol


class CacheStore(Protocol):
    """Shared cache operations. A miss is an empty string, never an exception."""

    enabled: bool

    async def get(self, key: str) -> str: ...

    async def set(self, key: str, value: str, ttl_seconds: int) -> None: ...

    async def delete(self, key: str) -> None: ...

    def flight(self, key: str) -> AbstractAsyncContextManager[None]: ...

    async def aclose(self) -> None: ...
