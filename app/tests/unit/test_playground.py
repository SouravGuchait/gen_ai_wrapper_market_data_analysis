import asyncio
from pathlib import Path

import httpx

from app.playground.gradio_app import (
    build_interface,
    message_uses_analytics,
    post_analytics,
    post_chat,
)


def test_playground_posts_only_to_the_chat_endpoint() -> None:
    seen: dict[str, str] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["authorization"] = request.headers["authorization"]
        body = request.read()
        seen["body"] = body.decode()
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "conversation_id": None,
                    "response": "RSI is a momentum indicator.",
                    "provider": "xai",
                    "model": "configured-model",
                    "input_tokens": 4,
                    "output_tokens": 6,
                    "total_tokens": 10,
                },
                "errors": None,
            },
        )

    async def call() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            reply = await post_chat("http://api.test/", "access-token", "Explain RSI", client)
        assert reply.error == ""
        assert reply.text == "RSI is a momentum indicator."
        assert reply.provider == "xai"
        assert reply.model == "configured-model"
        assert reply.total_tokens == 10

    asyncio.run(call())
    assert seen["path"] == "/api/v1/assistant/chat/"
    assert seen["authorization"] == "Bearer access-token"
    assert "Explain RSI" in seen["body"]
    source = Path(build_interface.__code__.co_filename).read_text()
    assert "app.llm" not in source
    assert "ChatOpenAI" not in source
    assert "app.clients" not in source


def test_playground_does_not_call_the_api_without_a_token() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("API was called without a token")

    async def call() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            reply = await post_chat("http://api.test", "  ", "hello", client)
        assert reply.error == "Authentication required"

    asyncio.run(call())


def test_playground_shows_a_safe_api_error() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            502,
            json={"success": False, "data": None, "errors": ["LLM provider request failed"]},
        )

    async def call() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            reply = await post_chat("http://api.test", "access-token", "hello", client)
        assert reply.text == ""
        assert reply.error == "LLM provider request failed"
        assert "access-token" not in reply.error

    asyncio.run(call())


def test_playground_posts_analytics_questions_to_the_analytics_endpoint() -> None:
    seen: dict[str, str] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["authorization"] = request.headers["authorization"]
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "conversation_id": "",
                    "answer": "The latest 20-day SMA is taken from Django.",
                    "intent": "analytics",
                    "data": {
                        "metric": "sma",
                        "instrument_symbol": "AAPL",
                        "timeframe": "1d",
                        "window": 20,
                        "results": [{"sma": None}, {"sma": 191.25}],
                    },
                    "sources": [],
                    "status": "completed",
                },
                "errors": None,
            },
        )

    async def call() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            reply = await post_analytics(
                "http://api.test/",
                "access-token",
                "What is AAPL's last 20-day SMA?",
                client,
            )
        assert reply.error == ""
        assert "Django" in reply.text
        assert "intent=analytics" in reply.detail
        assert "GET /api/v1/analytics" not in reply.detail
        assert "access-token" not in reply.text

    asyncio.run(call())
    assert seen["path"] == "/api/v1/assistant/analytics/"
    assert seen["authorization"] == "Bearer access-token"


def test_rejected_token_is_shown() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "Invalid or expired access token"})

    async def call() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            reply = await post_analytics("http://api.test/", "expired-token", "SMA", client)
        assert reply.error == "Invalid or expired access token"
        assert "expired-token" not in reply.error

    asyncio.run(call())


def test_figure_questions_use_the_analytics_endpoint() -> None:
    assert message_uses_analytics("ACME last 20 days return and sma")
    assert message_uses_analytics("daily returns of sma")
    assert message_uses_analytics("what's the sma of core book in 2029 to 2030")
    assert message_uses_analytics("what's the drawdown on acme and xlon")
    assert message_uses_analytics(
        "What is the drawdown for ACME on XLON from 2030-06-01 to 2031-04-10?"
    )
    assert message_uses_analytics("Compare the 14-day RSI of ACME and BETA")
    assert not message_uses_analytics("What is a portfolio?")
    assert not message_uses_analytics("what is atr rsi bollinger stochastic")
    assert not message_uses_analytics("What is drawdown?")


def test_playground_interface_builds_without_launching() -> None:
    demo = build_interface("http://api.test")
    assert demo is not None
