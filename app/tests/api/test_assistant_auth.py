from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.clients.django import DjangoClient
from app.core.config import Settings
from app.llm.factory import provider_config
from app.llm.providers.openai_compatible import OpenAICompatibleProvider
from app.llm.rate_limit import RateLimiter
from app.main import app
from app.services.llm_service import logger as llm_logger

_PROMPT = "Explain the last upload"


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "llm_provider": "xai",
            "llm_model_id": "configured-model",
            "llm_api_key": "sk-test-secret",
            "llm_base_url": "https://example.invalid/v1",
            "llm_max_output_tokens": 64,
            "llm_timeout_seconds": 5.0,
            "llm_max_retries": 0,
        }
    )


def _clear_state() -> None:
    for name in ("django_client", "llm_provider", "llm_rate_limiter"):
        if hasattr(app.state, name):
            delattr(app.state, name)


def perform_chat(
    django_response: httpx.Response,
    *,
    token: str | None = "test-access-token",
    body: dict[str, object] | None = None,
    user_message: str = _PROMPT,
) -> tuple[int, str, dict[str, str], httpx.Request | None, AsyncMock]:
    seen_request: httpx.Request | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_request
        seen_request = request
        return django_response

    model = ChatOpenAI(
        model="configured-model",
        api_key=SecretStr("unused"),
        base_url="https://example.invalid/v1",
        max_retries=0,
        timeout=5,
    )

    async def sleeper(_delay: float) -> None:
        return None

    app.state.django_client = DjangoClient(
        "http://django.test/",
        transport=httpx.MockTransport(handler),
    )
    app.state.llm_rate_limiter = RateLimiter(10, 60)
    app.state.llm_provider = OpenAICompatibleProvider(provider_config(_settings()), model, sleeper)
    mock = AsyncMock(
        return_value=AIMessage(
            content="RSI is a momentum indicator.",
            id="provider-request-1",
            response_metadata={"finish_reason": "stop"},
            usage_metadata={"input_tokens": 4, "output_tokens": 6, "total_tokens": 10},
        )
    )
    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    payload = body
    if payload is None:
        payload = {"message": user_message, "conversation_id": None}
    try:
        with patch.object(ChatOpenAI, "ainvoke", mock), TestClient(app) as client:
            response = client.request(
                "POST",
                "/api/v1/assistant/chat/",
                json=payload,
                headers=headers,
            )
    finally:
        _clear_state()

    return response.status_code, response.text, dict(response.headers), seen_request, mock


def test_chat_forwards_bearer_token_and_returns_the_model_answer() -> None:
    with patch.object(llm_logger, "info") as log_info:
        status_code, body, _, request, mock = perform_chat(
            httpx.Response(200, json={"id": 21, "username": "alice"})
        )

    assert status_code == 200
    payload = httpx.Response(200, text=body).json()
    assert payload["success"] is True
    assert payload["errors"] is None
    assert payload["data"]["response"] == "RSI is a momentum indicator."
    assert payload["data"]["provider"] == "xai"
    assert payload["data"]["model"] == "configured-model"
    assert payload["data"]["conversation_id"] is None
    assert payload["data"]["total_tokens"] == 10
    assert request is not None
    assert request.url.path == "/api/v1/auth/me/"
    assert request.headers["Authorization"] == "Bearer test-access-token"
    assert mock.await_count == 1
    rendered = " ".join(str(call) for call in log_info.call_args_list)
    assert "user_id=%s" in rendered
    assert "'21'" in rendered
    assert "test-access-token" not in rendered
    assert _PROMPT not in rendered
    assert "sk-test-secret" not in body


@pytest.mark.parametrize("status_code", [401, 403])
def test_chat_rejects_django_authentication_failures(status_code: int) -> None:
    actual_status, body, headers, _, mock = perform_chat(
        httpx.Response(status_code, json={"detail": "private"})
    )

    assert actual_status == 401
    assert headers["www-authenticate"] == "Bearer"
    assert body == '{"detail":"Invalid or expired access token"}'
    assert mock.await_count == 0


def test_chat_rejects_missing_token_without_calling_django() -> None:
    status_code, _, headers, request, mock = perform_chat(
        httpx.Response(200, json={"id": 21}), token=None
    )

    assert status_code == 401
    assert headers["www-authenticate"] == "Bearer"
    assert request is None
    assert mock.await_count == 0


@pytest.mark.parametrize(
    ("django_response", "expected_status"),
    [
        (httpx.Response(400), 502),
        (httpx.Response(404), 502),
        (httpx.Response(429), 503),
        (httpx.Response(503), 503),
        (httpx.Response(200, text="not-json"), 502),
        (httpx.Response(200, json=["unexpected", "array"]), 502),
        (httpx.Response(200, json={}), 502),
    ],
)
def test_chat_handles_django_unavailability_and_invalid_user_payloads(
    django_response: httpx.Response,
    expected_status: int,
) -> None:
    status_code, _, _, _, mock = perform_chat(django_response)

    assert status_code == expected_status
    assert mock.await_count == 0


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": ""},
        {"message": "  "},
        {"message": "x" * 4001},
        {"message": "hi", "user_id": 10},
    ],
)
def test_chat_validates_request_body(body: dict[str, object]) -> None:
    status_code, _, _, request, mock = perform_chat(httpx.Response(200, json={"id": 21}), body=body)

    assert status_code == 422
    assert request is not None
    assert mock.await_count == 0


def test_chat_keeps_users_isolated_when_conversation_ids_match() -> None:
    seen: list[tuple[str, str]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        token = request.headers["authorization"]
        if token.endswith("alice-token"):
            return httpx.Response(200, json={"id": 21, "username": "alice"})
        return httpx.Response(200, json={"id": 22, "username": "bob"})

    model = ChatOpenAI(
        model="configured-model",
        api_key=SecretStr("unused"),
        base_url="https://example.invalid/v1",
        max_retries=0,
        timeout=5,
    )

    async def sleeper(_delay: float) -> None:
        return None

    async def invoke(_model: object, messages: list[object], **_kwargs: object) -> AIMessage:
        user_text = ""
        if len(messages) > 0:
            content = getattr(messages[-1], "content", "")
            if isinstance(content, str):
                user_text = content
        seen.append((user_text, ""))
        return AIMessage(content=f"answer:{user_text}", id="provider-request-1")

    app.state.django_client = DjangoClient(
        "http://django.test/",
        transport=httpx.MockTransport(handler),
    )
    app.state.llm_rate_limiter = RateLimiter(10, 60)
    app.state.llm_provider = OpenAICompatibleProvider(provider_config(_settings()), model, sleeper)
    try:
        with patch.object(ChatOpenAI, "ainvoke", invoke), TestClient(app) as client:
            alice = client.post(
                "/api/v1/assistant/chat/",
                json={"message": "alice question", "conversation_id": "shared"},
                headers={"Authorization": "Bearer alice-token"},
            )
            bob = client.post(
                "/api/v1/assistant/chat/",
                json={"message": "bob question", "conversation_id": "shared"},
                headers={"Authorization": "Bearer bob-token"},
            )
    finally:
        _clear_state()

    assert alice.status_code == 200
    assert bob.status_code == 200
    assert alice.json()["data"]["response"] == "answer:alice question"
    assert bob.json()["data"]["response"] == "answer:bob question"
    assert alice.json()["data"]["conversation_id"] == "shared"
    assert [item[0] for item in seen] == ["alice question", "bob question"]
    assert "bob question" not in alice.text
    assert "alice question" not in bob.text
