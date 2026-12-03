import json
from dataclasses import dataclass
from typing import Protocol

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import traceable
from pydantic import ValidationError

from app.graphs.records import RuleStage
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


class RuleSteps(Protocol):
    async def fetch_context(self, configuration_id: str, authorization: str) -> str: ...

    async def validate_context(self, context_json: str, request_id: str, user_id: str) -> str: ...

    async def interpret_instruction(
        self,
        context_json: str,
        authorization: str,
        request_id: str,
        user_id: str,
    ) -> str: ...

    async def validate_generated_rules(
        self,
        draft_json: str,
        request_id: str,
        user_id: str,
    ) -> str: ...


def read_stage(raw: str) -> RuleStage:
    try:
        return RuleStage.model_validate_json(raw)
    except ValidationError:
        return RuleStage(status="failed", issues=["The workflow returned an unreadable result."])


def rule_route(status: str, retries: int, max_retries: int) -> str:
    named = {"candidate": "return_draft", "ambiguous": "clarification"}
    if status == "invalid_schema" and retries < max_retries:
        return "retry_generation"
    return named.get(status, "reject")


def context_route(status: str) -> str:
    named = {"rejected": "reject", "ambiguous": "ask_clarification"}
    return named.get(status, "interpret_instruction")


@dataclass(frozen=True)
class _StageWrite:
    count: int
    node: str
    route: str


def stage_text(stage: RuleStage, fallback: str) -> str:
    if stage.prompt_message != "":
        return stage.prompt_message
    if len(stage.issues) > 0:
        return " ".join(stage.issues)
    return fallback


class RuleInterpretationGraph:
    """Bounded rule workflow: fetch, validate, interpret, retry, or return a draft."""

    def __init__(
        self,
        steps: RuleSteps,
        limits: GraphLimits,
        checkpointer: BaseCheckpointSaver,
    ) -> None:
        self._steps = steps
        self._limits = limits
        self._graph = self._compile(checkpointer)

    @traceable(
        name="rule_interpretation_graph",
        run_type="chain",
        process_inputs=redact_graph_inputs,
        process_outputs=redact_graph_output,
    )
    async def run(self, call: GraphCall, authorization: str) -> WorkflowState:
        result = await self._graph.ainvoke(state_for(call), runnable_config(call, authorization))
        remember_graph(call, "rule_interpretation")
        return state_from(result)

    async def checkpoint_text(self, call: GraphCall) -> str:
        snapshot = await self._graph.aget_state(runnable_config(call, ""))
        return json.dumps(snapshot.values, default=str)

    def _compile(self, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
        builder = StateGraph(WorkflowState)
        builder.add_node("fetch_context", self.fetch_context)
        builder.add_node("validate_context", self.validate_context)
        builder.add_node("interpret_instruction", self.interpret_instruction)
        builder.add_node("validate_generated_rules", self.validate_generated_rules)
        builder.add_node("detect_ambiguity", self.detect_ambiguity)
        builder.add_node("retry_generation", self.retry_generation)
        builder.add_node("return_draft", self.return_draft)
        builder.add_node("ask_clarification", self.ask_clarification)
        builder.add_node("reject", self.reject)
        builder.add_edge(START, "fetch_context")
        builder.add_conditional_edges(
            "fetch_context",
            self.follow_route,
            {"validate_context": "validate_context", "stop": END},
        )
        builder.add_conditional_edges(
            "validate_context",
            self.follow_route,
            {
                "interpret_instruction": "interpret_instruction",
                "ask_clarification": "ask_clarification",
                "reject": "reject",
                "stop": END,
            },
        )
        builder.add_conditional_edges(
            "interpret_instruction",
            self.follow_route,
            {"validate_generated_rules": "validate_generated_rules", "stop": END},
        )
        builder.add_conditional_edges(
            "validate_generated_rules",
            self.follow_route,
            {"detect_ambiguity": "detect_ambiguity", "stop": END},
        )
        builder.add_conditional_edges(
            "detect_ambiguity",
            self.follow_route,
            {
                "retry_generation": "retry_generation",
                "return_draft": "return_draft",
                "clarification": "ask_clarification",
                "reject": "reject",
                "stop": END,
            },
        )
        builder.add_conditional_edges(
            "retry_generation",
            self.follow_route,
            {"interpret_instruction": "interpret_instruction", "stop": END},
        )
        builder.add_edge("return_draft", END)
        builder.add_edge("ask_clarification", END)
        builder.add_edge("reject", END)
        return builder.compile(checkpointer=checkpointer, name="rule_interpretation")

    def follow_route(self, state: WorkflowState) -> str:
        if state["route"] == "stop":
            return "stop"
        return state["route"]

    async def fetch_context(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "fetch_context")
        raw = await self._steps.fetch_context(
            state["configuration_id"],
            read_authorization(config),
        )
        write = _StageWrite(count, "fetch_context", "validate_context")
        return _stage_update(state, write, raw, config)

    async def validate_context(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "validate_context")
        raw = await self._steps.validate_context(
            clean_text(state["sanitized_tool_result"], config),
            state["request_id"],
            state["user_id"],
        )
        stage = read_stage(clean_text(raw, config))
        write = _StageWrite(count, "validate_context", context_route(stage.status))
        return _recorded(state, write, stage)

    async def interpret_instruction(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "interpret_instruction")
        raw = await self._steps.interpret_instruction(
            clean_text(state["sanitized_tool_result"], config),
            read_authorization(config),
            state["request_id"],
            state["user_id"],
        )
        write = _StageWrite(count, "interpret_instruction", "validate_generated_rules")
        return _stage_update(state, write, raw, config)

    async def validate_generated_rules(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "validate_generated_rules")
        raw = await self._steps.validate_generated_rules(
            clean_text(state["sanitized_tool_result"], config),
            state["request_id"],
            state["user_id"],
        )
        write = _StageWrite(count, "validate_generated_rules", "detect_ambiguity")
        return _stage_update(state, write, raw, config)

    async def detect_ambiguity(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        del config
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "detect_ambiguity")
        stage = read_stage(state["sanitized_tool_result"])
        route = rule_route(
            stage.status,
            state["rule_retry_count"],
            self._limits.max_rule_generation_retries,
        )
        return _recorded(state, _StageWrite(count, "detect_ambiguity", route), stage)

    async def retry_generation(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        del config
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, "retry_generation")
        return {
            "workflow_step_count": count,
            "rule_retry_count": state["rule_retry_count"] + 1,
            "route": "interpret_instruction",
            "source_metadata": mark_node(state, "retry_generation"),
        }

    async def return_draft(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        return self._finish(state, config, "return_draft", "completed", "The rule draft is ready.")

    async def ask_clarification(
        self, state: WorkflowState, config: RunnableConfig
    ) -> dict[str, str | int]:
        fallback = "The instruction needs a clarification before a rule can be drafted."
        return self._finish(state, config, "ask_clarification", "clarification", fallback)

    async def reject(self, state: WorkflowState, config: RunnableConfig) -> dict[str, str | int]:
        return self._finish(state, config, "reject", "rejected", "The instruction was rejected.")

    def _finish(
        self,
        state: WorkflowState,
        config: RunnableConfig,
        node: str,
        status: str,
        fallback: str,
    ) -> dict[str, str | int]:
        count, blocked = advance_or_stop(state, self._limits.max_workflow_steps)
        if blocked:
            return stopped_state(state, count, node)
        stage = read_stage(state["sanitized_tool_result"])
        return {
            "workflow_step_count": count,
            "route": node,
            "tool_execution_status": status,
            "response_text": clean_text(stage_text(stage, fallback), config),
            "source_metadata": mark_node(state, node),
            "error_information": " ".join(stage.issues),
        }


def _stage_update(
    state: WorkflowState,
    write: _StageWrite,
    raw: str,
    config: RunnableConfig,
) -> dict[str, str | int]:
    return _recorded(state, write, read_stage(clean_text(raw, config)))


def _recorded(
    state: WorkflowState,
    write: _StageWrite,
    stage: RuleStage,
) -> dict[str, str | int]:
    return {
        "workflow_step_count": write.count,
        "sanitized_tool_result": stage.model_dump_json(),
        "route": write.route,
        "source_metadata": mark_node(state, write.node),
        "error_information": " ".join(stage.issues),
        "response_text": state["response_text"],
    }
