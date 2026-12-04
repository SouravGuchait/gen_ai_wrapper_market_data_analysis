import time
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError
from redis.exceptions import RedisError

from app.cache.keys import cache_key
from app.cache.protocol import CacheStore


class ConversationNote(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    user_id: str
    conversation_id: str
    route: str
    stored_at: float


class ConversationState:
    """Short-lived route note. This is not a LangGraph checkpoint and it stores no question text."""

    def __init__(self, store: CacheStore, ttl_seconds: int) -> None:
        self._store = store
        self._ttl_seconds = ttl_seconds

    async def remember(self, user_id: str, conversation_id: str, route: str) -> None:
        if conversation_id == "":
            return
        note = ConversationNote(
            user_id=user_id,
            conversation_id=conversation_id,
            route=route,
            stored_at=time.time(),
        )
        try:
            await self._store.set(
                self._key(user_id, conversation_id), note.model_dump_json(), self._ttl_seconds
            )
        except (TimeoutError, OSError, RedisError):
            return

    async def read(self, user_id: str, conversation_id: str) -> ConversationNote | None:
        note = _note(await self._raw(user_id, conversation_id))
        if note is None or note.user_id != user_id or note.conversation_id != conversation_id:
            return None
        return note

    async def _raw(self, user_id: str, conversation_id: str) -> str:
        try:
            return await self._store.get(self._key(user_id, conversation_id))
        except (TimeoutError, OSError, RedisError):
            return ""

    def _key(self, user_id: str, conversation_id: str) -> str:
        return cache_key(
            "conversation",
            {"user_id": user_id, "conversation_id": conversation_id},
        )


def _note(raw: str) -> ConversationNote | None:
    if raw == "":
        return None
    try:
        return ConversationNote.model_validate_json(raw)
    except ValidationError:
        return None
