import asyncio
from pathlib import Path

import httpx

from app.playground.gradio_app import build_interface, post_chat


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


def test_playground_interface_builds_without_launching() -> None:
    demo = build_interface("http://api.test")
    assert demo is not None
