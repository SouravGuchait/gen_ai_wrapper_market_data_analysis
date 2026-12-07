"""SSE frames for a screened assistant answer."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Coroutine

import pytest
from pydantic import BaseModel

from app.ai.services.chat_service import ChatAnswer
from app.api import chat_stream
from app.api.chat_stream import chat_frames, guarded_events, text_chunks
from app.llm.exceptions import LocalRateLimitError
from app.llm.schemas import LLMResponse, TokenUsage
from app.security.exceptions import GuardrailBlocked


def test_text_chunks_join_back_including_repeated_spaces() -> None:
    text = "RSI  compares gains."
    assert "".join(text_chunks(text)) == text


def test_frames_start_with_status_then_tokens_then_done() -> None:
    body = _body(lambda: _ready("RSI compares gains."))

    assert body.index("event: status") < body.index("event: token")
    assert body.index("event: token") < body.index("event: done")
    assert "RSI " in body
    assert "compares gains." in body
    done = body.split("event: done\ndata: ", 1)[1].strip()
    payload = json.loads(done)
    assert payload["success"] is True
    assert payload["data"]["response"] == "RSI compares gains."
    assert "sk-" not in body


def test_long_answer_emits_keepalive_while_the_model_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chat_stream, "_KEEPALIVE_SECONDS", 0.01)
    body = asyncio.run(_events(_slow))

    assert ": keepalive" in body
    assert body.index(": keepalive") < body.index("event: token")
    assert "RSI compares gains." in body


def test_guardrail_and_rate_limit_become_error_events() -> None:
    blocked = _body(_blocked)
    limited = _body(_limited)

    assert "event: error" in blocked
    assert "Request blocked by security policy." in blocked
    assert "event: token" not in blocked
    assert "Too many LLM requests" in limited
    assert '"status_code":429' in limited


async def _events(load: Callable[[], Coroutine[None, None, tuple[str, BaseModel]]]) -> str:
    parts: list[str] = []
    async for frame in guarded_events(load):
        parts.append(frame)
    return "".join(parts)


async def _slow() -> tuple[str, BaseModel]:
    await asyncio.sleep(0.05)
    answer = await _ready("RSI compares gains.")
    return answer.response.text, chat_stream.envelope(answer)


def _body(load: Callable[[], Awaitable[ChatAnswer]]) -> str:
    async def read() -> str:
        parts: list[str] = []
        async for frame in chat_frames(load):
            parts.append(frame)
        return "".join(parts)

    return asyncio.run(read())


async def _ready(text: str) -> ChatAnswer:
    return ChatAnswer(
        response=LLMResponse(
            text=text,
            provider="xai",
            model="configured-model",
            finish_reason="stop",
            usage=TokenUsage(input_tokens=1, output_tokens=2, total_tokens=3),
            request_id="req-1",
            duration_seconds=0,
        ),
        conversation_id="conv-1",
    )


async def _blocked() -> ChatAnswer:
    raise GuardrailBlocked("prompt_injection")


async def _limited() -> ChatAnswer:
    raise LocalRateLimitError("Too many LLM requests")
