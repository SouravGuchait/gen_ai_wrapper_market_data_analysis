import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from http import HTTPStatus

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, ValidationError

from app.llm.exceptions import (
    InvalidProviderResponse,
    InvalidStructuredOutput,
    LLMError,
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TransientLLMError,
    UnexpectedProviderError,
)
from app.llm.schemas import (
    GenerationConfig,
    LLMResponse,
    ProviderConfig,
    SelectedToolCall,
    TokenUsage,
)

Sleeper = Callable[[float], Awaitable[None]]
_BACKOFF_BASE_SECONDS = 0.25
_BACKOFF_CAP_SECONDS = 2.0
_BACKOFF_MULTIPLIER = 2
logger = logging.getLogger(__name__)

_MappedError = tuple[type[Exception], type[LLMError], str]
_MAPPED_ERRORS: tuple[_MappedError, ...] = (
    (APITimeoutError, ProviderTimeoutError, "LLM provider timed out"),
    (RateLimitError, ProviderRateLimitError, "LLM provider rate limit exceeded"),
    (APIConnectionError, ProviderUnavailableError, "LLM provider is unavailable"),
    (InternalServerError, ProviderUnavailableError, "LLM provider is unavailable"),
    (AuthenticationError, ProviderAuthenticationError, "LLM provider rejected the credentials"),
    (
        OutputParserException,
        InvalidStructuredOutput,
        "LLM provider returned invalid structured output",
    ),
    (ValidationError, InvalidStructuredOutput, "LLM provider returned invalid structured output"),
)


class StructuredPayload(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="ignore")

    raw: AIMessage
    parsed: object | None = None
    parsing_error: BaseException | None = None


class OpenAICompatibleProvider:
    """xAI and OpenRouter share one LangChain OpenAI-compatible chat model."""

    def __init__(self, config: ProviderConfig, model: ChatOpenAI, sleeper: Sleeper) -> None:
        self._config: ProviderConfig = config
        self.provider_name: str = config.provider_name
        self.model_id: str = config.model_id
        self.base_url: str = config.base_url
        self.extra_headers: tuple[tuple[str, str], ...] = config.extra_headers
        self._model: ChatOpenAI = model
        self._sleep: Sleeper = sleeper

    def __repr__(self) -> str:
        return f"OpenAICompatibleProvider(provider={self.provider_name}, model={self.model_id})"

    async def generate(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
    ) -> LLMResponse:
        messages = _messages(system_message, user_message)
        started = asyncio.get_running_loop().time()
        message = await self._call_with_retry(lambda: self._invoke(messages, config))
        elapsed = asyncio.get_running_loop().time() - started
        return _response(self.provider_name, self.model_id, message, elapsed)

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        schema: type[T],
    ) -> T:
        parsed, _usage = await self.generate_structured_result(
            system_message=system_message,
            user_message=user_message,
            config=config,
            schema=schema,
        )
        return parsed

    async def generate_structured_result[T: BaseModel](
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        schema: type[T],
    ) -> tuple[T, TokenUsage]:
        messages = _messages(system_message, user_message)
        started = asyncio.get_running_loop().time()
        try:
            parsed, raw = await self._call_with_retry(
                lambda: self._invoke_structured(messages, config, schema)
            )
        except LLMError as exc:
            logger.warning(
                "llm_structured_failed provider=%s model=%s error=%s",
                self.provider_name,
                self.model_id,
                type(exc).__name__,
            )
            raise
        usage = _usage(raw)
        logger.info(
            "llm_structured provider=%s model=%s duration_ms=%d input_tokens=%d "
            "output_tokens=%d total_tokens=%d request_id=%s error=",
            self.provider_name,
            self.model_id,
            int((asyncio.get_running_loop().time() - started) * 1000),
            usage.input_tokens,
            usage.output_tokens,
            usage.total_tokens,
            raw.id or "",
        )
        return parsed, usage

    async def complete_with_tools(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        tools: Sequence[type[BaseModel]],
    ) -> list[SelectedToolCall]:
        """Ask the model which approved tools to call. This does not execute them."""
        messages = _messages(system_message, user_message)
        started = asyncio.get_running_loop().time()
        message = await self._call_with_retry(lambda: self._invoke_tools(messages, config, tools))
        logger.info(
            "llm_tools provider=%s model=%s duration_ms=%d tool_calls=%d",
            self.provider_name,
            self.model_id,
            int((asyncio.get_running_loop().time() - started) * 1000),
            len(message.tool_calls),
        )
        return _selected_calls(message)

    async def aclose(self) -> None:
        await self._model.root_async_client.close()

    async def _call_with_retry[T](self, call: Callable[[], Awaitable[T]]) -> T:
        attempt = 0
        while True:
            try:
                return await call()
            except TransientLLMError:
                if attempt >= self._config.max_retries:
                    raise
                delay = _BACKOFF_BASE_SECONDS * (_BACKOFF_MULTIPLIER**attempt)
                await self._sleep(min(delay, _BACKOFF_CAP_SECONDS))
                attempt += 1

    async def _invoke(self, messages: list[BaseMessage], config: GenerationConfig) -> AIMessage:
        try:
            return await self._model.ainvoke(
                messages,
                temperature=config.temperature,
                max_tokens=config.max_output_tokens,
            )
        except Exception as exc:
            raise _provider_error(exc) from None

    async def _invoke_structured[T: BaseModel](
        self,
        messages: list[BaseMessage],
        config: GenerationConfig,
        schema: type[T],
    ) -> tuple[T, AIMessage]:
        runnable = self._model.with_structured_output(
            schema,
            method="function_calling",
            include_raw=True,
        )
        try:
            payload = await runnable.ainvoke(
                messages,
                temperature=config.temperature,
                max_tokens=config.max_output_tokens,
            )
        except Exception as exc:
            raise _provider_error(exc) from None
        return _parse_structured(schema, payload)

    async def _invoke_tools(
        self,
        messages: list[BaseMessage],
        config: GenerationConfig,
        tools: Sequence[type[BaseModel]],
    ) -> AIMessage:
        bound = self._model.bind_tools(list(tools))
        try:
            result = await bound.ainvoke(
                messages,
                temperature=config.temperature,
                max_tokens=config.max_output_tokens,
            )
        except Exception as exc:
            raise _provider_error(exc) from None
        if not isinstance(result, AIMessage):
            raise InvalidProviderResponse("LLM provider returned an invalid response")
        return result


def _messages(system_message: str, user_message: str) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    cleaned_system = system_message.strip()
    if cleaned_system != "":
        messages.append(SystemMessage(content=cleaned_system))
    messages.append(HumanMessage(content=user_message))
    return messages


def _provider_error(exc: Exception) -> LLMError:
    mapped = _mapped_error(exc)
    if mapped is not None:
        return mapped
    if isinstance(exc, APIStatusError):
        return _status_error(exc.status_code)
    return UnexpectedProviderError("LLM provider request failed")


def _mapped_error(exc: Exception) -> LLMError | None:
    if isinstance(exc, LLMError):
        return exc
    for error_type, mapped_type, message in _MAPPED_ERRORS:
        if isinstance(exc, error_type):
            return mapped_type(message)
    return None


def _status_error(status_code: int) -> LLMError:
    error: LLMError = UnexpectedProviderError("LLM provider request failed")
    if status_code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
        error = ProviderAuthenticationError("LLM provider rejected the credentials")
    elif status_code == HTTPStatus.TOO_MANY_REQUESTS:
        error = ProviderRateLimitError("LLM provider rate limit exceeded")
    elif status_code >= HTTPStatus.INTERNAL_SERVER_ERROR:
        error = ProviderUnavailableError("LLM provider is unavailable")
    return error


def _parse_structured[T: BaseModel](schema: type[T], payload: object) -> tuple[T, AIMessage]:
    try:
        structured = StructuredPayload.model_validate(payload)
    except ValidationError:
        raise InvalidStructuredOutput("LLM provider returned invalid structured output") from None
    if structured.parsing_error is not None or structured.parsed is None:
        raise InvalidStructuredOutput("LLM provider returned invalid structured output")
    try:
        return schema.model_validate(structured.parsed), structured.raw
    except ValidationError:
        raise InvalidStructuredOutput("LLM provider returned invalid structured output") from None


def _selected_calls(message: AIMessage) -> list[SelectedToolCall]:
    selected: list[SelectedToolCall] = []
    for call in message.tool_calls:
        selected.append(
            SelectedToolCall(name=str(call["name"]), arguments=_scalar_args(call["args"]))
        )
    return selected


def _scalar_args(value: object) -> dict[str, str | int | float | bool]:
    if not isinstance(value, dict):
        raise InvalidProviderResponse("LLM provider returned an invalid response")
    parsed: dict[str, str | int | float | bool] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise InvalidProviderResponse("LLM provider returned an invalid response")
        parsed[key] = _scalar(item)
    return parsed


def _scalar(item: object) -> str | int | float | bool:
    if isinstance(item, bool | str):
        return item
    if isinstance(item, int):
        return item
    if isinstance(item, float):
        return item
    raise InvalidProviderResponse("LLM provider returned an invalid response")


def _response(provider: str, model: str, message: AIMessage, elapsed: float) -> LLMResponse:
    text = message.content
    if not isinstance(text, str) or text.strip() == "":
        raise InvalidProviderResponse("LLM provider returned an invalid response")
    finish_reason = ""
    if "finish_reason" in message.response_metadata:
        finish_reason = str(message.response_metadata["finish_reason"])
    request_id = ""
    if message.id is not None:
        request_id = message.id
    return LLMResponse(
        text=text,
        provider=provider,
        model=model,
        finish_reason=finish_reason,
        usage=_usage(message),
        request_id=request_id,
        duration_seconds=round(elapsed, 6),
        error="",
    )


def _usage(message: AIMessage) -> TokenUsage:
    reported = message.usage_metadata
    if reported is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=reported["input_tokens"],
        output_tokens=reported["output_tokens"],
        total_tokens=reported["total_tokens"],
    )
