import json
import re
from dataclasses import dataclass
from typing import Protocol

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import traceable
from pydantic import ValidationError

from app.graphs.records import GraphContext, ResultList, ToolPayload
from app.graphs.state import (
    WorkflowState,
    advance_or_stop,
    clean_text,
    mark_node,
    read_authorization,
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

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_DOC_STUB = (
    "Documentation retrieval is not part of this workflow yet. "
    "Ask a conceptual question, or ask for an analytics figure from your account."
)
_UNKNOWN = (
    "That question is outside this assistant. "
    "Ask about the platform, a validation rule, or an analytics figure from your account."
)
_UNGROUNDED = "The analytics figures could not be confirmed from the service data."
_EMPTY = "Enter a question about the platform or your analytics."
_ANALYTICS = frozenset({"analytics", "comparison"})
_EXPLAIN = frozenset({"conceptual", "general_technical"})
_DOCS = frozenset({"documentation", "architecture", "troubleshooting", "validation_rules"})


class AssistanceSteps(Protocol):
    async def classify_intent(self, context_json: str) -> str: ...

    async def next_tool(self, context_json: str, completed: int, authorization: str) -> str: ...

    async def execute_tool(self, tool_json: str, context_json: str, authorization: str) -> str: ...

    async def explain(self, context_json: str, intent: str, payload: str) -> str: ...


@dataclass(frozen=True)
class _Out:
    count: int
    node: str
    route: str
    text: str
    status: str


def assistance_destination(intent: str) -> str:
    routes = {
        "analytics": "execute_tool",
        "comparison": "execute_tool",
        "conceptual": "explain_answer",
        "general_technical": "explain_answer",
        "documentation": "documentation_stub",
        "architecture": "documentation_stub",
        "troubleshooting": "documentation_stub",
        "validation_rules": "documentation_stub",
    }
    return routes.get(intent, "unsupported_scope")


def numbers_grounded(answer: str, payload: str) -> bool:
    corpus = grounding_corpus(payload)
    return all(number in corpus for number in _NUMBER.findall(answer))


def grounding_corpus(raw: str) -> str:
    try:
        listed = ResultList.model_validate_json(raw)
    except ValidationError:
        return raw
    parts = [_payload_data(item) for item in listed.items]
    return "\n".join(parts)


def context_json(state: WorkflowState) -> str:
    return GraphContext(
        user_id=state["user_id"],
        request_id=state["request_id"],
        conversation_id=state["conversation_id"],
        configuration_id=state["configuration_id"],
        question=state["current_user_question"],
    ).model_dump_json()


class AssistanceGraph:
    """Bounded assistance workflow. Documentation intents stop at a retrieval hook."""

    def __init__(
        self,
        steps: AssistanceSteps,
        pipeline: GuardrailPipeline,
        limits: GraphLimits,
        checkpointer: BaseCheckpointSaver,
    ) -> None:
        self._steps = steps
        self._pipeline = pipeline
        self._limits = limits
        self._graph = self._compile(checkpointer)

    @traceable(
        name="assistance_graph",
        run_type="chain",
        process_inputs=redact_graph_inputs,
        process_outputs=redact_graph_output,
    )
    async def run(self, call: GraphCall, authorization: str) -> WorkflowState:
        result = await self._graph.ainvoke(state_for(call), runnable_config(call, authorization))
        remember_graph(call, "assistance")
        return state_from(result)

    async def checkpoint_text(self, call: GraphCall) -> str:
        snapshot = await self._graph.aget_state(runnable_config(call, ""))
        return json.dumps(snapshot.values, default=str)

    def _compile(self, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
        builder = StateGraph(WorkflowState)
        builder.add_node("validate_request", self.validate_request)
        builder.add_node("classify_intent", self.classify_intent)
        builder.add_node("execute_tool", self.execute_tool)
        builder.add_node("explain_answer", self.explain_answer)
        builder.add_node("documentation_stub", self.documentation_stub)
        builder.add_node("unsupported_scope", self.unsupported_scope)
        builder.add_node("check_grounding", self.check_grounding)
        builder.add_node("format_response", self.format_response)
        builder.add_edge(START, "validate_request")
        builder.add_conditional_edges(
            "validate_request",
            self.follow_route,
            {
                "classify_intent": "classify_intent",
                "format_response": "format_response",
                "stop": END,
            },
        )
        builder.add_conditional_edges(
            "classify_intent",
            self.follow_route,
            {
                "execute_tool": "execute_tool",
                "explain_answer": "explain_answer",
                "documentation_stub": "documentation_stub",
                "unsupported_scope": "unsupported_scope",
                "stop": END,
            },
        )
        builder.add_conditional_edges(
            "execute_tool",
            self.follow_route,
            {
                "execute_tool": "execute_tool",
                "explain_answer": "explain_answer",
                "stop": END,
            },
        )
        builder.add_conditional_edges(
            "explain_answer",
            self.follow_route,
            {
                "check_grounding": "check_grounding",
                "format_response": "format_response",
                "stop": END,
            },
        )
        builder.add_edge("documentation_stub", "format_response")
        builder.add_edge("unsupported_scope", "format_response")
        builder.add_edge("check_grounding", "format_response")
        builder.add_edge("format_response", END)
        return builder.compile(checkpointer=checkpointer, name="assistance")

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
            return _reply(
                state, _Out(count, "validate_request", "format_response", _EMPTY, "rejected")
            )
        try:
            cleaned = self._pipeline.screen_input(question, state["request_id"], state["user_id"])
        except GuardrailBlocked:
            blocked_reply = _Out(
                count, "validate_request", "format_response", BLOCKED_REASON, "rejected"
            )
            return _reply(state, blocked_reply)
        return {
            "workflow_step_count": count,
            "current_user_question": cleaned,
            "route": "classify_intent",
            "source_metadata": mark_node(state, "validate_request"),
        }

    async def classify_intent(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        del config
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "classify_intent")
        intent = clean_label(await self._steps.classify_intent(context_json(state)))
        return {
            "workflow_step_count": count,
            "detected_intent": intent,
            "route": assistance_destination(intent),
            "source_metadata": mark_node(state, "classify_intent"),
        }

    async def execute_tool(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "execute_tool")
        if state["tool_execution_count"] >= self._limits.max_tool_executions:
            return _handoff(state, count, "execute_tool", "explain_answer")
        return await self._run_one_tool(state, config, count)

    async def explain_answer(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "explain_answer")
        text = await self._steps.explain(
            context_json(state),
            state["detected_intent"],
            state["sanitized_tool_result"],
        )
        route = "format_response"
        if state["detected_intent"] in _ANALYTICS:
            route = "check_grounding"
        outgoing = _Out(
            count,
            "explain_answer",
            route,
            clean_text(text, config),
            state["tool_execution_status"],
        )
        return _reply(state, outgoing)

    async def documentation_stub(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        del config
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "documentation_stub")
        outgoing = _Out(
            count, "documentation_stub", "format_response", _DOC_STUB, "pending_retrieval"
        )
        return _reply(state, outgoing)

    async def unsupported_scope(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        del config
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "unsupported_scope")
        outgoing = _Out(count, "unsupported_scope", "format_response", _UNKNOWN, "unsupported")
        return _reply(state, outgoing)

    async def check_grounding(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        del config
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "check_grounding")
        text = state["response_text"]
        status = "completed"
        if not numbers_grounded(text, state["sanitized_tool_result"]):
            text = _UNGROUNDED
            status = "ungrounded"
        return _reply(state, _Out(count, "check_grounding", "format_response", text, status))

    async def format_response(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "format_response")
        text = clean_text(state["response_text"], config)
        try:
            text = self._pipeline.screen_output(text, state["request_id"], state["user_id"])
        except GuardrailBlocked:
            text = BLOCKED_REASON
        outgoing = _Out(
            count,
            "format_response",
            "format_response",
            text,
            state["tool_execution_status"],
        )
        return _reply(state, outgoing)

    async def _run_one_tool(
        self,
        state: WorkflowState,
        config: RunnableConfig,
        count: int,
    ) -> dict[str, str | int]:
        token = read_authorization(config)
        context = context_json(state)
        tool_json = await self._selected_tool(state, context, token, config)
        if tool_json == "":
            return _handoff(state, count, "execute_tool", "explain_answer")
        result = await self._steps.execute_tool(tool_json, context, token)
        completed = state["tool_execution_count"] + 1
        nxt = clean_text(await self._steps.next_tool(context, completed, token), config)
        route = "explain_answer"
        if nxt != "" and completed < self._limits.max_tool_executions:
            route = "execute_tool"
        else:
            nxt = ""
        return {
            "workflow_step_count": count,
            "selected_tool": nxt,
            "validated_tool_arguments": clean_text(tool_json, config),
            "tool_execution_count": completed,
            "tool_execution_status": "executed",
            "sanitized_tool_result": _append_result(
                state["sanitized_tool_result"], clean_text(result, config)
            ),
            "route": route,
            "source_metadata": mark_node(state, "execute_tool"),
        }

    async def _selected_tool(
        self,
        state: WorkflowState,
        context: str,
        token: str,
        config: RunnableConfig,
    ) -> str:
        if state["selected_tool"] != "":
            return clean_text(state["selected_tool"], config)
        raw = await self._steps.next_tool(context, state["tool_execution_count"], token)
        return clean_text(raw, config)


def clean_label(intent: str) -> str:
    cleaned = intent.strip().lower()
    if cleaned in _ANALYTICS or cleaned in _EXPLAIN or cleaned in _DOCS:
        return cleaned
    if cleaned in {"unknown", "unsupported"}:
        return cleaned
    return "unknown"


def _payload_data(item: str) -> str:
    try:
        return ToolPayload.model_validate_json(item).data_json
    except ValidationError:
        return item


def _append_result(existing: str, item: str) -> str:
    items: list[str] = []
    if existing != "":
        items.extend(_prior_items(existing))
    items.append(item)
    return ResultList(items=items).model_dump_json()


def _prior_items(existing: str) -> list[str]:
    try:
        return list(ResultList.model_validate_json(existing).items)
    except ValidationError:
        return [existing]


def _reply(state: WorkflowState, outgoing: _Out) -> dict[str, str | int]:
    return {
        "workflow_step_count": outgoing.count,
        "route": outgoing.route,
        "response_text": outgoing.text,
        "tool_execution_status": outgoing.status,
        "source_metadata": mark_node(state, outgoing.node),
        "sanitized_tool_result": state["sanitized_tool_result"],
        "detected_intent": state["detected_intent"],
    }


def _handoff(state: WorkflowState, count: int, node: str, route: str) -> dict[str, str | int]:
    return {
        "workflow_step_count": count,
        "route": route,
        "selected_tool": "",
        "source_metadata": mark_node(state, node),
        "tool_execution_count": state["tool_execution_count"],
        "sanitized_tool_result": state["sanitized_tool_result"],
    }
