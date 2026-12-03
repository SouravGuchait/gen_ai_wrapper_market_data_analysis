"""Server-sent events for one screened assistant answer."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable

from pydantic import BaseModel, ConfigDict

from app.ai.services.chat_service import ChatAnswer
from app.llm.exceptions import LLMError
from app.llm.http import http_error
from app.schemas.assistant import ChatData, ChatEnvelope
from app.security.exceptions import BLOCKED_REASON, GuardrailBlocked
from app.tools.errors import AnalyticsUpstreamError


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
    load: Callable[[], Awaitable[tuple[str, BaseModel]]],
    thoughts: tuple[str, ...] = (),
) -> AsyncIterator[str]:
    opening = thoughts or ("Checking the question against the safety rules.",)
    for line in opening:
        yield _frame("status", StreamText(text=line))
    try:
        text, done = await load()
    except GuardrailBlocked:
        yield _frame("error", StreamFailure(message=BLOCKED_REASON, status_code=400))
        return
    except LLMError as exc:
        status_code, message = http_error(exc)
        yield _frame("error", StreamFailure(message=message, status_code=status_code))
        return
    except AnalyticsUpstreamError as exc:
        yield _frame("error", StreamFailure(message=exc.message, status_code=exc.status_code))
        return
    yield _frame("status", StreamText(text="Writing the answer from what I found."))
    for piece in text_chunks(text):
        yield _frame("token", StreamText(text=piece))
    yield f"event: done\ndata: {done.model_dump_json()}\n\n"


def _frame(event: str, payload: StreamText | StreamFailure) -> str:
    return f"event: {event}\ndata: {payload.model_dump_json()}\n\n"
