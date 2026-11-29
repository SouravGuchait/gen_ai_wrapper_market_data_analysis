import asyncio
from collections.abc import Sequence
from unittest.mock import patch

import httpx2
import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from openai import APITimeoutError, RateLimitError
from pydantic import SecretStr, ValidationError

from app.core.config import Settings
from app.llm.exceptions import InvalidStructuredOutput, ProviderRateLimitError, ProviderTimeoutError
from app.llm.factory import provider_config
from app.llm.providers.openai_compatible import OpenAICompatibleProvider
from app.llm.schemas import GenerationConfig
from app.llm.structured import RuleDraft

_CONFIG = GenerationConfig(temperature=0.0, max_output_tokens=32, timeout_seconds=5.0)
_DRAFT = {
    "status": "draft",
    "rules": [
        {
            "field": "close",
            "operator": "greater_than_or_equal",
            "value": 0,
            "action": "reject_record",
        }
    ],
    "clarification_required": False,
    "clarification_questions": [],
}


class _Runnable:
    def __init__(self, results: Sequence[object]) -> None:
        self.results: list[object] = list(results)
        self.calls = 0

    async def ainvoke(self, _messages: object, **_kwargs: object) -> object:
        result = self.results[self.calls]
        self.calls += 1
        if isinstance(result, Exception):
            raise result
        return result


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "llm_provider": "xai",
            "llm_model_id": "configured-model",
            "llm_api_key": "sk-test-secret",
            "llm_base_url": "https://example.invalid/v1",
            "llm_max_retries": 1,
        }
    )


def _payload(parsed: object, parsing_error: BaseException | None = None) -> dict[str, object]:
    return {
        "raw": AIMessage(
            content="{}",
            id="structured-1",
            usage_metadata={"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
        ),
        "parsed": parsed,
        "parsing_error": parsing_error,
    }


def _request() -> httpx2.Request:
    return httpx2.Request("POST", "https://example.invalid/v1/chat/completions")


async def _run(results: Sequence[object]) -> tuple[RuleDraft | None, Exception | None, _Runnable]:
    async def sleeper(_delay: float) -> None:
        return None

    model = ChatOpenAI(
        model="configured-model",
        api_key=SecretStr("unused"),
        base_url="https://example.invalid/v1",
        max_retries=0,
        timeout=5,
    )
    provider = OpenAICompatibleProvider(provider_config(_settings()), model, sleeper)
    runnable = _Runnable(results)

    def with_structured_output(*_args: object, **_kwargs: object) -> _Runnable:
        return runnable

    caught: Exception | None = None
    parsed: RuleDraft | None = None
    try:
        with patch.object(ChatOpenAI, "with_structured_output", with_structured_output):
            parsed = await provider.generate_structured(
                system_message="system",
                user_message="close must be at least zero",
                config=_CONFIG,
                schema=RuleDraft,
            )
    except Exception as exc:
        caught = exc
    finally:
        await provider.aclose()
    return parsed, caught, runnable


def test_structured_output_validates_a_rule_draft() -> None:
    parsed, error, runnable = asyncio.run(_run([_payload(_DRAFT)]))

    assert error is None
    assert parsed is not None
    assert parsed.status == "draft"
    assert parsed.rules[0].field == "close"
    assert parsed.rules[0].operator == "greater_than_or_equal"
    assert parsed.rules[0].value == 0
    assert parsed.clarification_required is False
    assert runnable.calls == 1


def test_invalid_structured_output_is_not_retried() -> None:
    parsed, error, runnable = asyncio.run(
        _run([_payload({"status": "approved"}, ValueError("schema"))])
    )

    assert parsed is None
    assert isinstance(error, InvalidStructuredOutput)
    assert runnable.calls == 1
    assert "sk-test-secret" not in str(error)


def test_structured_validation_failure_is_not_retried() -> None:
    parsed, error, runnable = asyncio.run(_run([_payload({"status": "approved"})]))

    assert parsed is None
    assert isinstance(error, InvalidStructuredOutput)
    assert runnable.calls == 1


def test_structured_timeout_stops_at_the_retry_limit() -> None:
    parsed, error, runnable = asyncio.run(
        _run([APITimeoutError(_request()), APITimeoutError(_request())])
    )

    assert parsed is None
    assert isinstance(error, ProviderTimeoutError)
    assert runnable.calls == 2


def test_structured_rate_limit_can_recover() -> None:
    limited = RateLimitError(
        "slow down",
        response=httpx2.Response(429, request=_request()),
        body=None,
    )
    parsed, error, runnable = asyncio.run(_run([limited, _payload(_DRAFT)]))

    assert error is None
    assert parsed is not None
    assert parsed.rules[0].action == "reject_record"
    assert runnable.calls == 2


def test_rate_limit_after_retry_limit_is_provider_rate_limit() -> None:
    request = _request()
    first = RateLimitError("slow down", response=httpx2.Response(429, request=request), body=None)
    second = RateLimitError("slow down", response=httpx2.Response(429, request=request), body=None)
    _parsed, error, runnable = asyncio.run(_run([first, second]))

    assert isinstance(error, ProviderRateLimitError)
    assert runnable.calls == 2


def test_rule_draft_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        RuleDraft.model_validate({**_DRAFT, "approved": True})
