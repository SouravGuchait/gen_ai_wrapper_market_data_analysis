"""Server-sent events for one screened assistant answer."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine

from pydantic import BaseModel, ConfigDict

from app.ai.services.chat_service import ChatAnswer
from app.llm.exceptions import LLMError
from app.llm.http import http_error
from app.schemas.assistant import ChatData, ChatEnvelope
from app.security.exceptions import BLOCKED_REASON, GuardrailBlocked
from app.tools.errors import AnalyticsUpstreamError

_KEEPALIVE_SECONDS = 10.0
_KEEPALIVE = ": keepalive\n\n"


class StreamText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


class StreamFailure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str
    status_code: int


def text_chunks(text: str) -> tuple[str, ...]:
    """Split on spaces and keep them so the pieces join back to ``text``."""

    if text == "":
        return ()
    words = text.split(" ")
    if len(words) == 1:
        return (text,)
    chunks = [f"{word} " for word in words[:-1]]
    tail = words[-1]
    if tail:
        chunks.append(tail)
    return tuple(chunks)


def envelope(answer: ChatAnswer) -> ChatEnvelope:
    usage = answer.response.usage
    return ChatEnvelope(
        success=True,
        data=ChatData(
            conversation_id=answer.conversation_id,
            response=answer.response.text,
            provider=answer.response.provider,
            model=answer.response.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
        ),
    )


async def chat_frames(load: Callable[[], Awaitable[ChatAnswer]]) -> AsyncIterator[str]:
    """Yield a status line first, then tokens from the already screened answer."""

    async def wrapped() -> tuple[str, BaseModel]:
        answer = await load()
        return answer.response.text, envelope(answer)

    async for frame in guarded_events(wrapped):
        yield frame


async def guarded_events(
    load: Callable[[], Coroutine[None, None, tuple[str, BaseModel]]],
    thoughts: tuple[str, ...] = (),
) -> AsyncIterator[str]:
    for line in _opening(thoughts):
        yield _frame("status", StreamText(text=line))
    task = asyncio.create_task(load())
    async for comment in _keepalive(task):
        yield comment
    failure = _failure_frame(task)
    if failure is not None:
        yield failure
        return
    text, done = task.result()
    for frame in _answer_frames(text, done):
        yield frame


def _opening(thoughts: tuple[str, ...]) -> tuple[str, ...]:
    if thoughts:
        return thoughts
    return ("Checking the question against the safety rules.",)


async def _keepalive(task: asyncio.Task[tuple[str, BaseModel]]) -> AsyncIterator[str]:
    while not task.done():
        await asyncio.wait({task}, timeout=_KEEPALIVE_SECONDS)
        if task.done():
            return
        yield _KEEPALIVE


def _failure_frame(task: asyncio.Task[tuple[str, BaseModel]]) -> str | None:
    error = task.exception()
    if error is None:
        return None
    payload = _failure_payload(error)
    if payload is None:
        raise error
    status_code, message = payload
    return _frame("error", StreamFailure(message=message, status_code=status_code))


def _failure_payload(error: BaseException) -> tuple[int, str] | None:
    if isinstance(error, GuardrailBlocked):
        return 400, BLOCKED_REASON
    if isinstance(error, LLMError):
        return http_error(error)
    return _upstream_failure(error)


def _upstream_failure(error: BaseException) -> tuple[int, str] | None:
    if isinstance(error, AnalyticsUpstreamError):
        return error.status_code, error.message
    return None


def _answer_frames(text: str, done: BaseModel) -> tuple[str, ...]:
    frames = [_frame("status", StreamText(text="Writing the answer from what I found."))]
    frames.extend(_frame("token", StreamText(text=piece)) for piece in text_chunks(text))
    frames.append(f"event: done\ndata: {done.model_dump_json()}\n\n")
    return tuple(frames)


def _frame(event: str, payload: StreamText | StreamFailure) -> str:
    return f"event: {event}\ndata: {payload.model_dump_json()}\n\n"
