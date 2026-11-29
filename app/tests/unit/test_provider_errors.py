import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from pydantic import SecretStr

from app.core.config import Settings
from app.llm.exceptions import (
    InvalidProviderResponse,
    LLMError,
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnexpectedProviderError,
)
from app.llm.factory import create_llm_provider, provider_config
from app.llm.http import http_error
from app.llm.providers.openai_compatible import OpenAICompatibleProvider
from app.llm.schemas import GenerationConfig, LLMResponse

_SECRET = "sk-test-secret"
_CONFIG = GenerationConfig(temperature=0.0, max_output_tokens=32, timeout_seconds=5.0)


@dataclass
class Generated:
    result: LLMResponse | None
    error: Exception | None
    mock: AsyncMock
    delays: list[float]


def _settings(**overrides: object) -> Settings:
    payload: dict[str, object] = {
        "llm_provider": "xai",
        "llm_model_id": "configured-model",
        "llm_api_key": _SECRET,
        "llm_base_url": "https://example.invalid/v1",
        "llm_max_output_tokens": 32,
        "llm_timeout_seconds": 5.0,
        "llm_max_retries": 0,
    }
    payload.update(overrides)
    return Settings.model_validate(payload)


def _message(content: str, *, usage: bool = True) -> AIMessage:
    if usage:
        return AIMessage(
            content=content,
            id="provider-request-1",
            response_metadata={"finish_reason": "stop"},
            usage_metadata={"input_tokens": 20, "output_tokens": 50, "total_tokens": 70},
        )
    return AIMessage(
        content=content,
        id="provider-request-1",
        response_metadata={"finish_reason": "stop"},
    )


def _request() -> httpx2.Request:
    return httpx2.Request("POST", "https://example.invalid/v1/chat/completions")


class _StatusError(Protocol):
    def __call__(
        self,
        message: str,
        *,
        response: httpx2.Response,
        body: object,
    ) -> Exception: ...


def _http_error(status_code: int, error_type: _StatusError, message: str) -> Exception:
    request = _request()
    response = httpx2.Response(status_code, request=request)
    return error_type(message, response=response, body={"api_key": _SECRET})


async def _generate(
    *,
    result: AIMessage | None = None,
    error: Exception | None = None,
    sequence: Sequence[object] | None = None,
    max_retries: int = 0,
    provider_name: str = "xai",
) -> Generated:
    delays: list[float] = []

    async def sleeper(delay: float) -> None:
        delays.append(delay)

    model = ChatOpenAI(
        model="configured-model",
        api_key=SecretStr("unused"),
        base_url="https://example.invalid/v1",
        max_retries=0,
        timeout=5,
    )
    provider = OpenAICompatibleProvider(
        provider_config(_settings(llm_provider=provider_name, llm_max_retries=max_retries)),
        model,
        sleeper,
    )
    mock = AsyncMock()
    if sequence is not None:
        mock.side_effect = sequence
    elif error is not None:
        mock.side_effect = error
    else:
        mock.return_value = result
    caught: Exception | None = None
    generated: LLMResponse | None = None
    try:
        with patch.object(ChatOpenAI, "ainvoke", mock):
            generated = await provider.generate(
                system_message="system",
                user_message="Explain what a moving average is",
                config=_CONFIG,
            )
    except Exception as exc:
        caught = exc
    finally:
        await provider.aclose()
    return Generated(result=generated, error=caught, mock=mock, delays=delays)


def _run(
    *,
    result: AIMessage | None = None,
    error: Exception | None = None,
    sequence: Sequence[object] | None = None,
    max_retries: int = 0,
    provider_name: str = "xai",
) -> Generated:
    return asyncio.run(
        _generate(
            result=result,
            error=error,
            sequence=sequence,
            max_retries=max_retries,
            provider_name=provider_name,
        )
    )


def test_successful_response_is_normalized() -> None:
    generated = _run(result=_message("A moving average smooths prices."))
    result = generated.result

    assert generated.error is None
    assert result is not None
    assert result.text == "A moving average smooths prices."
    assert result.provider == "xai"
    assert result.model == "configured-model"
    assert result.finish_reason == "stop"
    assert result.request_id == "provider-request-1"
    assert result.duration_seconds >= 0
    assert result.error == ""
    assert result.usage.input_tokens == 20
    assert result.usage.output_tokens == 50
    assert result.usage.total_tokens == 70
    call = generated.mock.await_args
    assert call is not None
    messages = call.args[0]
    assert isinstance(messages[-1], HumanMessage)
    assert messages[-1].content == "Explain what a moving average is"
    assert call.kwargs["max_tokens"] == 32
    assert _SECRET not in repr(result)


def test_token_usage_can_be_absent() -> None:
    generated = _run(result=_message("A moving average smooths prices.", usage=False))

    assert generated.result is not None
    assert generated.result.usage.input_tokens == 0
    assert generated.result.usage.output_tokens == 0
    assert generated.result.usage.total_tokens == 0


@pytest.mark.parametrize(
    "message",
    [
        _message(""),
        _message("   "),
    ],
)
def test_empty_provider_response_is_rejected(message: AIMessage) -> None:
    generated = _run(result=message)

    assert isinstance(generated.error, InvalidProviderResponse)


@pytest.mark.parametrize(
    ("error", "expected", "status_code"),
    [
        (
            _http_error(429, RateLimitError, f"slow down {_SECRET}"),
            ProviderRateLimitError,
            429,
        ),
        (APITimeoutError(request=_request()), ProviderTimeoutError, 504),
        (APIConnectionError(request=_request()), ProviderUnavailableError, 503),
        (_http_error(503, InternalServerError, "down"), ProviderUnavailableError, 503),
        (
            _http_error(401, AuthenticationError, f"bad {_SECRET}"),
            ProviderAuthenticationError,
            502,
        ),
        (_http_error(400, BadRequestError, "bad request"), UnexpectedProviderError, 502),
    ],
)
def test_provider_errors_are_normalized(
    error: Exception,
    expected: type[LLMError],
    status_code: int,
) -> None:
    generated = _run(error=error)

    assert isinstance(generated.error, expected)
    mapped_status, message = http_error(generated.error)
    assert mapped_status == status_code
    assert _SECRET not in message
    assert _SECRET not in str(generated.error)


def test_timeout_is_retried_and_authentication_failure_is_not() -> None:
    success = _message("Recovered.", usage=False)
    timeout = _run(
        sequence=[APITimeoutError(request=_request()), success],
        max_retries=1,
    )
    assert timeout.error is None
    assert timeout.result is not None
    assert timeout.result.text == "Recovered."
    assert timeout.mock.await_count == 2
    assert timeout.delays == [0.25]

    denied = _run(
        error=_http_error(401, AuthenticationError, "nope"),
        max_retries=1,
    )
    assert isinstance(denied.error, ProviderAuthenticationError)
    assert denied.mock.await_count == 1
    assert denied.delays == []


def test_retry_limit_stops_after_the_configured_attempts() -> None:
    generated = _run(
        sequence=[APITimeoutError(request=_request()), APITimeoutError(request=_request())],
        max_retries=1,
    )

    assert isinstance(generated.error, ProviderTimeoutError)
    assert generated.mock.await_count == 2
    assert generated.delays == [0.25]


def test_rate_limit_is_retried() -> None:
    generated = _run(
        sequence=[
            _http_error(429, RateLimitError, "slow down"),
            _message("Recovered.", usage=False),
        ],
        max_retries=1,
    )

    assert generated.error is None
    assert generated.result is not None
    assert generated.result.text == "Recovered."
    assert generated.mock.await_count == 2


def test_openrouter_headers_are_configured() -> None:
    provider = create_llm_provider(
        _settings(
            llm_provider="openrouter",
            openrouter_api_key="openrouter-test-key",
            openrouter_base_url="https://openrouter.example/api/v1",
            openrouter_http_referer="https://app.example",
            openrouter_app_title="Market Data AI",
        )
    )
    try:
        headers = provider._model.default_headers
        assert headers is not None
        assert headers["HTTP-Referer"] == "https://app.example"
        assert headers["X-Title"] == "Market Data AI"
        assert provider.extra_headers == (
            ("HTTP-Referer", "https://app.example"),
            ("X-Title", "Market Data AI"),
        )
    finally:
        asyncio.run(provider.aclose())


def test_provider_repr_hides_the_api_key() -> None:
    provider = create_llm_provider(_settings())
    try:
        assert _SECRET not in repr(provider)
        assert _SECRET not in repr(provider._config)
        assert _SECRET not in repr(provider._model)
    finally:
        asyncio.run(provider.aclose())
