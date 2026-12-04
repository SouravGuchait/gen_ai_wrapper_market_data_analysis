from langgraph.checkpoint.memory import InMemorySaver

from app.ai.services.chat_service import ChatAnswer
from app.api.dependencies import ChatBundle
from app.cache.analytics_cache import build_executor
from app.cache.answers import text_answer
from app.cache.fast_path import TurnContext
from app.cache.metrics import CacheMetrics
from app.cache.protocol import CacheStore
from app.core.config import Settings
from app.graphs.assistance_graph import AssistanceGraph
from app.graphs.assistance_steps import (
    AnalyticsAssistanceSteps,
    PromptedAnswer,
    StructuredIntentClassifier,
)
from app.graphs.tracing import GraphCall, GraphLimits
from app.prompts.ai_assistant import AI_ASSISTANT
from app.security.pipeline import GuardrailPipeline
from app.services.analytics_service import AnalyticsAssistant, AnalyticsReferenceLookup


class AssistanceWorkflow:
    """Full assistance graph for mixed questions. Checkpoints stay in memory for this request.

    Durable LangGraph recovery stays on ``REDIS_URL`` and is not this cache.
    """

    def __init__(
        self,
        bundle: ChatBundle,
        settings: Settings,
        bearer_token: str,
        store: CacheStore,
        metrics: CacheMetrics,
    ) -> None:
        self._bundle = bundle
        self._settings = settings
        self._bearer = bearer_token
        self._store = store
        self._metrics = metrics

    async def run(self, turn: TurnContext) -> ChatAnswer:
        state = await self._graph().run(_call(turn), self._bearer)
        provider = self._bundle.provider
        return text_answer(
            state["response_text"],
            provider.provider_name,
            provider.model_id,
            turn.conversation_id,
            turn.request_id,
        )

    def _graph(self) -> AssistanceGraph:
        pipeline = GuardrailPipeline(self._settings.max_prompt_chars)
        return AssistanceGraph(self._steps(pipeline), pipeline, self._limits(), InMemorySaver())

    def _steps(self, pipeline: GuardrailPipeline) -> AnalyticsAssistanceSteps:
        provider = self._bundle.provider
        return AnalyticsAssistanceSteps(
            StructuredIntentClassifier(provider, self._bundle.limiter, self._settings),
            self._assistant(pipeline),
            PromptedAnswer(provider, self._bundle.limiter, self._settings, AI_ASSISTANT),
            self._settings,
        )

    def _assistant(self, pipeline: GuardrailPipeline) -> AnalyticsAssistant:
        executor = build_executor(
            self._bundle.client,
            self._settings,
            pipeline,
            self._store,
            self._metrics,
        )
        return AnalyticsAssistant(
            self._bundle.provider,
            self._bundle.limiter,
            executor,
            AnalyticsReferenceLookup(self._bundle.retriever, pipeline),
            pipeline,
        )

    def _limits(self) -> GraphLimits:
        return GraphLimits(
            max_workflow_steps=self._settings.max_workflow_steps,
            max_rule_generation_retries=self._settings.max_rule_generation_retries,
            max_tool_executions=self._settings.max_tool_executions,
        )


def _call(turn: TurnContext) -> GraphCall:
    return GraphCall(
        user_id=turn.user_id,
        request_id=turn.request_id,
        conversation_id=turn.conversation_id,
        question=turn.message,
    )
