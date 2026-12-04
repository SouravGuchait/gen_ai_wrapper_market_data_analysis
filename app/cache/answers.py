import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError
from redis.exceptions import RedisError

from app.ai.services.chat_service import ChatAnswer
from app.cache.keys import cache_key
from app.cache.metrics import CacheMetrics
from app.cache.protocol import CacheStore
from app.llm.schemas import LLMResponse, TokenUsage


class StoredChat(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    text: str
    provider: str
    model: str
    scope: str
    user_id: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    stored_at: float
    compute_ms: int = 0


@dataclass(frozen=True)
class AnswerWrite:
    key: str
    answer: ChatAnswer
    scope: str
    owner_user_id: str
    ttl_seconds: int
    compute_ms: int


class AnswerCache:
    """Exact answers for stable and documentation questions. Live figures are not stored here."""

    def __init__(self, store: CacheStore, metrics: CacheMetrics) -> None:
        self._store = store
        self._metrics = metrics
        self.outcome = "bypass"

    async def read(self, key: str, scope: str, user_id: str) -> ChatAnswer | None:
        stored = _parse(await self._load(key))
        if stored is None:
            self.outcome = "miss"
            return None
        if not _visible(stored, scope, user_id):
            self.outcome = "blocked"
            self._metrics.blocked += 1
            return None
        self.outcome = "hit"
        self._metrics.time_saved_ms += stored.compute_ms
        return _to_answer(stored, user_id)

    async def write(self, item: AnswerWrite) -> None:
        stored = StoredChat(
            text=item.answer.response.text,
            provider=item.answer.response.provider,
            model=item.answer.response.model,
            scope=item.scope,
            user_id=item.owner_user_id,
            input_tokens=item.answer.response.usage.input_tokens,
            output_tokens=item.answer.response.usage.output_tokens,
            total_tokens=item.answer.response.usage.total_tokens,
            stored_at=time.time(),
            compute_ms=item.compute_ms,
        )
        await self._save(item.key, stored.model_dump_json(), item.ttl_seconds)
        self.outcome = "stored"

    async def fill(
        self,
        key: str,
        scope: str,
        user_id: str,
        ttl_seconds: int,
        producer: Callable[[], Awaitable[ChatAnswer]],
    ) -> ChatAnswer:
        async with self._store.flight(key):
            cached = await self.read(key, scope, user_id)
            if cached is not None:
                return cached
            started = time.perf_counter()
            answer = await producer()
            elapsed = int((time.perf_counter() - started) * 1000)
            await self.write(AnswerWrite(key, answer, scope, "", ttl_seconds, elapsed))
            return answer

    async def invalidate(self, key: str) -> None:
        await self._store.delete(key)

    async def _load(self, key: str) -> str:
        try:
            return await self._store.get(key)
        except (TimeoutError, OSError, RedisError):
            self.outcome = "unavailable"
            return ""

    async def _save(self, key: str, payload: str, ttl_seconds: int) -> None:
        try:
            await self._store.set(key, payload, ttl_seconds)
        except (TimeoutError, OSError, RedisError):
            self.outcome = "unavailable"


def answer_key(parts: dict[str, str]) -> str:
    return cache_key("answer", parts)


def text_answer(
    text: str,
    provider: str,
    model: str,
    conversation_id: str,
    request_id: str,
) -> ChatAnswer:
    return ChatAnswer(
        response=LLMResponse(
            text=text,
            provider=provider,
            model=model,
            finish_reason="stop",
            usage=TokenUsage(),
            request_id=request_id,
            duration_seconds=0,
        ),
        conversation_id=conversation_id or None,
    )


def _parse(raw: str) -> StoredChat | None:
    try:
        return StoredChat.model_validate_json(raw)
    except ValidationError:
        return None


def _visible(stored: StoredChat, scope: str, user_id: str) -> bool:
    if stored.scope != scope:
        return False
    if stored.user_id == "":
        return True
    return stored.user_id == user_id


def _to_answer(stored: StoredChat, request_id: str) -> ChatAnswer:
    return ChatAnswer(
        response=LLMResponse(
            text=stored.text,
            provider=stored.provider,
            model=stored.model,
            finish_reason="stop",
            usage=TokenUsage(
                input_tokens=stored.input_tokens,
                output_tokens=stored.output_tokens,
                total_tokens=stored.total_tokens,
            ),
            request_id=request_id,
            duration_seconds=0,
        ),
        conversation_id=None,
    )
