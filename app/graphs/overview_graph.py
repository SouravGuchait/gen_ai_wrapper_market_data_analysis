import json
from typing import Protocol

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import traceable

from app.graphs.state import (
    WorkflowState,
    advance_or_stop,
    clean_text,
    mark_node,
    state_from,
    stopped_state,
)
from app.graphs.tracing import (
    GraphCall,
    GraphLimits,
    redact_graph_inputs,
    redact_graph_output,
    remember_graph,
    runnable_config,
    state_for,
)
from app.security.exceptions import BLOCKED_REASON, GuardrailBlocked
from app.security.pipeline import GuardrailPipeline

_SAFE_OVERVIEW = (
    "This platform keeps market data, portfolios, and validation rules in the Django application. "
    "The assistant explains those results. It does not calculate indicators or change records."
)


class OverviewAnswer(Protocol):
    """Produces one high-level answer. The graph screens the text before it is returned."""

    async def answer(self, question: str, request_id: str, user_id: str) -> str: ...


class ProjectOverviewGraph:
    """Answer a platform question without file paths, source layout, or secrets."""

    def __init__(
        self,
        answers: OverviewAnswer,
        pipeline: GuardrailPipeline,
        limits: GraphLimits,
        checkpointer: BaseCheckpointSaver,
    ) -> None:
        self._answers = answers
        self._pipeline = pipeline
        self._limits = limits
        self._graph = self._compile(checkpointer)

    @traceable(
        name="project_overview_graph",
        run_type="chain",
        process_inputs=redact_graph_inputs,
        process_outputs=redact_graph_output,
    )
    async def run(self, call: GraphCall, authorization: str) -> WorkflowState:
        result = await self._graph.ainvoke(state_for(call), runnable_config(call, authorization))
        remember_graph(call, "project_overview")
        return state_from(result)

    async def checkpoint_text(self, call: GraphCall) -> str:
        snapshot = await self._graph.aget_state(runnable_config(call, ""))
        return json.dumps(snapshot.values, default=str)

    def _compile(self, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
        builder = StateGraph(WorkflowState)
        builder.add_node("validate_request", self.validate_request)
        builder.add_node("answer_overview", self.answer_overview)
        builder.add_node("screen_output", self.screen_output)
        builder.add_edge(START, "validate_request")
        builder.add_conditional_edges(
            "validate_request",
            self.follow_route,
            {"answer_overview": "answer_overview", "screen_output": "screen_output", "stop": END},
        )
        builder.add_conditional_edges(
            "answer_overview",
            self.follow_route,
            {"screen_output": "screen_output", "stop": END},
        )
        builder.add_edge("screen_output", END)
        return builder.compile(checkpointer=checkpointer, name="project_overview")

    def follow_route(self, state: WorkflowState) -> str:
        if state["route"] == "stop":
            return "stop"
        return state["route"]

    async def validate_request(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        del config
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "validate_request")
        return self._screened_question(state, count)

    def _screened_question(self, state: WorkflowState, count: int) -> dict[str, str | int]:
        question = state["current_user_question"].strip()
        if question == "":
            return _text(state, count, "validate_request", "screen_output", _SAFE_OVERVIEW)
        try:
            cleaned = self._pipeline.screen_input(question, state["request_id"], state["user_id"])
        except GuardrailBlocked:
            return _text(state, count, "validate_request", "screen_output", BLOCKED_REASON)
        return {
            "workflow_step_count": count,
            "current_user_question": cleaned,
            "route": "answer_overview",
            "source_metadata": mark_node(state, "validate_request"),
        }

    async def answer_overview(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "answer_overview")
        text = await self._answers.answer(
            state["current_user_question"],
            state["request_id"],
            state["user_id"],
        )
        return _text(state, count, "answer_overview", "screen_output", clean_text(text, config))

    async def screen_output(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "screen_output")
        text = clean_text(state["response_text"], config)
        try:
            text = self._pipeline.screen_output(text, state["request_id"], state["user_id"])
        except GuardrailBlocked:
            text = _SAFE_OVERVIEW
        if text.strip() == "":
            text = _SAFE_OVERVIEW
        return _text(state, count, "screen_output", "screen_output", text)


def _text(
    state: WorkflowState,
    count: int,
    node: str,
    route: str,
    text: str,
) -> dict[str, str | int]:
    return {
        "workflow_step_count": count,
        "route": route,
        "response_text": text,
        "detected_intent": "overview",
        "tool_execution_status": "completed",
        "source_metadata": mark_node(state, node),
    }
