from collections.abc import Sequence
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from app.clients.django import DjangoClient
from app.core.config import Settings
from app.llm.factory import provider_config
from app.llm.providers.openai_compatible import OpenAICompatibleProvider
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMResponse, SelectedToolCall, TokenUsage
from app.main import app
from app.retrieval.exceptions import RetrievalNotConfigured
from app.services.llm_service import logger as llm_logger

_QUESTION = "What is AAPL's last 20-day SMA?"


class _ScriptedProvider(OpenAICompatibleProvider):
    def __init__(self, calls: list[SelectedToolCall], text: str) -> None:
        model = ChatOpenAI(
            model="configured-model",
            api_key=SecretStr("unused"),
            base_url="https://example.invalid/v1",
            max_retries=0,
            timeout=5,
        )

        async def sleeper(_delay: float) -> None:
            return None

        super().__init__(provider_config(_settings()), model, sleeper)
        self.calls = calls
        self.text = text
        self.prompts: list[str] = []

    async def complete_with_tools(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        tools: Sequence[type[BaseModel]],
    ) -> list[SelectedToolCall]:
        del system_message, config, tools
        self.prompts.append(user_message)
        return self.calls

    async def generate(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
    ) -> LLMResponse:
        del system_message, config
        self.prompts.append(user_message)
        return LLMResponse(
            text=self.text,
            provider=self.provider_name,
            model=self.model_id,
            finish_reason="stop",
            usage=TokenUsage(input_tokens=2, output_tokens=3, total_tokens=5),
            request_id="provider-request-1",
            duration_seconds=0.01,
        )


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "llm_provider": "xai",
            "llm_model_id": "configured-model",
            "llm_api_key": "sk-test-secret",
            "llm_base_url": "https://example.invalid/v1",
            "llm_max_retries": 0,
        }
    )


def _clear_state() -> None:
    for name in ("django_client", "llm_provider", "llm_rate_limiter", "retrieval_resources"):
        if hasattr(app.state, name):
            delattr(app.state, name)


def test_analytics_route_returns_django_figures_for_the_authenticated_user() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/auth/me/"):
            return httpx.Response(200, json={"id": 21, "username": "alice"})
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {"results": [{"sma": None}, {"sma": 191.25}]},
            },
        )

    provider = _ScriptedProvider(
        [
            SelectedToolCall(
                name="get_moving_average",
                arguments={
                    "instrument_symbol": "AAPL",
                    "indicator": "sma",
                    "timeframe": "1d",
                    "window": 20,
                },
            )
        ],
        "The latest 20-day SMA is taken from Django.",
    )
    app.state.django_client = DjangoClient(
        "http://django.test/", transport=httpx.MockTransport(handler)
    )
    app.state.llm_provider = provider
    app.state.llm_rate_limiter = RateLimiter(10, 60)
    try:
        with (
            patch(
                "app.api.dependencies.create_retrieval_resources",
                side_effect=RetrievalNotConfigured("Pinecone is not configured"),
            ),
            patch.object(llm_logger, "info") as log_info,
            TestClient(app) as client,
        ):
            response = client.post(
                "/api/v1/assistant/analytics/",
                json={"message": _QUESTION, "conversation_id": "conversation-id"},
                headers={"Authorization": "Bearer test-access-token"},
            )
    finally:
        _clear_state()

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["intent"] == "analytics"
    assert body["data"]["status"] == "completed"
    assert body["data"]["conversation_id"] == "conversation-id"
    assert body["data"]["data"]["results"][0]["sma"] is None
    assert body["data"]["data"]["results"][1]["sma"] == 191.25
    assert body["data"]["sources"] == []
    assert "GET /api/v1/analytics" not in response.text
    assert "Analytics guide" not in response.text
    holdings = [item for item in seen if item.url.path.endswith("/portfolios/")]
    analytics = [item for item in seen if item.url.path.endswith("/sma/")]
    assert holdings[0].headers["authorization"] == "Bearer test-access-token"
    assert "user_id" not in holdings[0].url.params
    assert analytics[0].headers["authorization"] == "Bearer test-access-token"
    assert analytics[0].url.path == "/api/v1/analytics/sma/"
    rendered = " ".join(str(call) for call in log_info.call_args_list)
    assert "'21'" in rendered
    assert "test-access-token" not in rendered
    assert "test-access-token" not in response.text
    assert _QUESTION not in rendered


def test_chat_figure_question_calls_django_drawdown() -> None:
    seen: list[httpx.Request] = []
    question = "What is the drawdown for ACME on XLON from 2030-06-01 to 2031-04-10?"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/auth/me/"):
            return httpx.Response(200, json={"id": 21, "username": "alice"})
        seen.append(request)
        if request.url.path.endswith("/drawdown/"):
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "results": [
                            {
                                "trading_date": "2031-04-10",
                                "drawdown": -0.12,
                                "maximum_drawdown": -0.12,
                            }
                        ],
                        "maximum_drawdown": -0.12,
                    },
                },
            )
        return httpx.Response(200, json={"success": True, "data": {"results": []}})

    provider = _ScriptedProvider(
        [
            SelectedToolCall(
                name="get_drawdown",
                arguments={
                    "instrument_symbol": "ACME1",
                    "exchange_code": "XLON",
                    "start_date": "2030-06-01",
                    "end_date": "2031-04-10",
                },
            )
        ],
        "unused",
    )
    app.state.django_client = DjangoClient(
        "http://django.test/", transport=httpx.MockTransport(handler)
    )
    app.state.llm_provider = provider
    app.state.llm_rate_limiter = RateLimiter(10, 60)
    try:
        with (
            patch(
                "app.api.dependencies.create_retrieval_resources",
                side_effect=RetrievalNotConfigured("Pinecone is not configured"),
            ),
            TestClient(app) as client,
        ):
            response = client.post(
                "/api/v1/assistant/chat/",
                json={"message": question, "conversation_id": "help-1"},
                headers={"Authorization": "Bearer test-access-token"},
            )
    finally:
        _clear_state()

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["intent"] == "analytics"
    assert body["data"]["conversation_id"] == "help-1"
    assert "response" not in body["data"]
    assert "-12" in body["data"]["answer"]
    assert body["data"]["sources"] == []
    assert "GET /api/v1/analytics" not in response.text
    assert "Analytics guide" not in response.text
    drawdown = [item for item in seen if item.url.path.endswith("/drawdown/")]
    assert drawdown[0].url.params["instrument_symbol"] == "ACME1"
    assert drawdown[0].url.params["exchange_code"] == "XLON"
    assert drawdown[0].url.params["start_date"] == "2030-06-01"
    assert drawdown[0].url.params["end_date"] == "2031-04-10"
    assert drawdown[0].headers["authorization"] == "Bearer test-access-token"


def test_analytics_route_maps_a_cross_user_denial() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/auth/me/"):
            return httpx.Response(200, json={"id": 21, "username": "alice"})
        return httpx.Response(403, json={"detail": "hidden portfolio"})

    provider = _ScriptedProvider(
        [
            SelectedToolCall(
                name="get_daily_returns",
                arguments={"portfolio_id": "core-book", "return_type": "simple"},
            )
        ],
        "unused",
    )
    app.state.django_client = DjangoClient(
        "http://django.test/", transport=httpx.MockTransport(handler)
    )
    app.state.llm_provider = provider
    app.state.llm_rate_limiter = RateLimiter(10, 60)
    try:
        with (
            patch(
                "app.api.dependencies.create_retrieval_resources",
                side_effect=RetrievalNotConfigured("Pinecone is not configured"),
            ),
            TestClient(app) as client,
        ):
            response = client.post(
                "/api/v1/assistant/analytics/",
                json={"message": "Show daily returns for my Core book portfolio"},
                headers={"Authorization": "Bearer test-access-token"},
            )
    finally:
        _clear_state()

    assert response.status_code == 403
    assert response.json()["errors"] == ["Django refused this analytics query"]
    assert "hidden portfolio" not in response.text
    assert "test-access-token" not in response.text
    assert provider.prompts[-1].startswith("Authenticated user holdings:")
    assert "Reference notes:" in provider.prompts[-1]
