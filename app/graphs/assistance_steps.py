import time

from langsmith import traceable
from pydantic import ValidationError

from app.core.config import Settings
from app.graphs.records import GraphContext, ResultList, ToolPayload, ToolRequest
from app.llm.base import LLMProvider
from app.llm.exceptions import LLMError
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, LLMRequest
from app.llm.structured import AssistanceIntent
from app.prompts.assistance_intent import ASSISTANCE_INTENT
from app.prompts.registry import PromptDefinition, render_prompt
from app.services.analytics_service import AnalyticsAssistant, AnalyticsRequest
from app.services.llm_service import run_llm


def redact_model_inputs(inputs: dict[str, object]) -> dict[str, str]:
    return {
        "request_id": _as_text(inputs.get("request_id")),
        "user_id": _as_text(inputs.get("user_id")),
    }


class PromptedAnswer:
    """One screened-later model answer for overview or conceptual assistance."""

    def __init__(
        self,
        provider: LLMProvider,
        limiter: RateLimiter,
        settings: Settings,
        prompt: PromptDefinition,
    ) -> None:
        self._provider = provider
        self._limiter = limiter
        self._settings = settings
        self._prompt = prompt

    @traceable(name="graph_prompted_answer", run_type="chain", process_inputs=redact_model_inputs)
    async def answer(self, question: str, request_id: str, user_id: str) -> str:
        rendered = render_prompt(self._prompt, {"message": question})
        result = await run_llm(
            self._provider,
            self._limiter,
            LLMRequest(
                message=rendered.user_message,
                system_message=rendered.system_message,
                config=_generation(self._settings),
                request_id=request_id,
                user_id=user_id,
            ),
        )
        return result.text


class StructuredIntentClassifier:
    def __init__(self, provider: LLMProvider, limiter: RateLimiter, settings: Settings) -> None:
        self._provider = provider
        self._limiter = limiter
        self._settings = settings

    @traceable(
        name="assistance_intent_classifier", run_type="chain", process_inputs=redact_model_inputs
    )
    async def classify(self, question: str, request_id: str, user_id: str) -> str:
        if not self._limiter.allow(user_id, time.monotonic()):
            return "unknown"
        rendered = render_prompt(ASSISTANCE_INTENT, {"message": question})
        try:
            parsed = await self._provider.generate_structured(
                system_message=rendered.system_message,
                user_message=rendered.user_message,
                config=_generation(self._settings),
                schema=AssistanceIntent,
            )
        except LLMError:
            return "unknown"
        return parsed.intent


class AnalyticsAssistanceSteps:
    """Assistance-graph steps. Analytics runs the existing assistant once per tool slot."""

    def __init__(
        self,
        classifier: StructuredIntentClassifier,
        assistant: AnalyticsAssistant,
        explainer: PromptedAnswer,
        settings: Settings,
    ) -> None:
        self._classifier = classifier
        self._assistant = assistant
        self._explainer = explainer
        self._settings = settings

    async def classify_intent(self, context_json: str) -> str:
        context = _context(context_json)
        return await self._classifier.classify(
            context.question,
            context.request_id,
            context.user_id,
        )

    async def next_tool(self, context_json: str, completed: int, authorization: str) -> str:
        del context_json, authorization
        if completed > 0:
            return ""
        return ToolRequest(name="analytics_batch").model_dump_json()

    async def execute_tool(self, tool_json: str, context_json: str, authorization: str) -> str:
        del tool_json
        context = _context(context_json)
        answer = await self._assistant.answer(
            AnalyticsRequest(
                message=context.question,
                config=_generation(self._settings),
                conversation_id=context.conversation_id,
                request_id=context.request_id,
                user_id=context.user_id,
                bearer_token=authorization,
            )
        )
        payload = ToolPayload(
            answer=answer.answer,
            data_json=answer.data.model_dump_json(),
            status=answer.status,
        )
        return payload.model_dump_json()

    async def explain(self, context_json: str, intent: str, payload: str) -> str:
        embedded = _embedded_answer(payload)
        if embedded != "":
            return embedded
        context = _context(context_json)
        if intent == "":
            return embedded
        return await self._explainer.answer(context.question, context.request_id, context.user_id)


def _generation(settings: Settings) -> GenerationConfig:
    return GenerationConfig(
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
        timeout_seconds=settings.llm_timeout_seconds,
    )


def _context(raw: str) -> GraphContext:
    try:
        return GraphContext.model_validate_json(raw)
    except ValidationError:
        return GraphContext(user_id="", request_id="", conversation_id="", question="")


def _embedded_answer(payload: str) -> str:
    try:
        listed = ResultList.model_validate_json(payload)
    except ValidationError:
        return ""
    answers = [_answer(item) for item in listed.items]
    return " ".join(item for item in answers if item != "")


def _answer(item: str) -> str:
    try:
        return ToolPayload.model_validate_json(item).answer
    except ValidationError:
        return ""


def _as_text(value: object) -> str:
    if isinstance(value, str):
        return value
    return ""
