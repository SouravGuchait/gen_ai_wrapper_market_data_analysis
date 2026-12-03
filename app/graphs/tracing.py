from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig
from langsmith.run_helpers import get_current_run_tree

from app.graphs.state import WorkflowState, blank_state, checkpoint_thread


@dataclass(frozen=True)
class GraphCall:
    user_id: str
    request_id: str
    conversation_id: str
    configuration_id: str = ""
    question: str = ""


@dataclass(frozen=True)
class GraphLimits:
    max_workflow_steps: int
    max_rule_generation_retries: int
    max_tool_executions: int


def redact_graph_inputs(inputs: dict[str, object]) -> dict[str, str]:
    """Trace metadata only. The bearer token and the question stay out of LangSmith."""
    call = inputs.get("call")
    if not isinstance(call, GraphCall):
        return {"request": "redacted"}
    return {
        "user_id": call.user_id,
        "request_id": call.request_id,
        "conversation_id": call.conversation_id,
        "configuration_id": call.configuration_id,
    }


def redact_graph_output(result: object) -> dict[str, str | int]:
    if not isinstance(result, dict):
        return {"status": "unavailable"}
    return {
        "route": _text(result.get("route")),
        "detected_intent": _text(result.get("detected_intent")),
        "tool_execution_status": _text(result.get("tool_execution_status")),
        "workflow_step_count": _count(result.get("workflow_step_count")),
        "error_information": _text(result.get("error_information")),
    }


def remember_graph(call: GraphCall, graph_name: str) -> None:
    run_tree = get_current_run_tree()
    if run_tree is None:
        return
    run_tree.metadata["request_id"] = call.request_id
    run_tree.metadata["user_id"] = call.user_id
    run_tree.metadata["conversation_id"] = call.conversation_id
    run_tree.metadata["graph"] = graph_name


def runnable_config(call: GraphCall, authorization: str) -> RunnableConfig:
    config: RunnableConfig = {"configurable": {}}
    config["configurable"]["thread_id"] = checkpoint_thread(
        call.user_id,
        call.conversation_id,
        call.request_id,
    )
    config["configurable"]["authorization"] = authorization
    return config


def state_for(call: GraphCall) -> WorkflowState:
    state = blank_state()
    state["conversation_id"] = call.conversation_id
    state["user_id"] = call.user_id
    state["request_id"] = call.request_id
    state["configuration_id"] = call.configuration_id
    state["current_user_question"] = call.question
    return state


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    return ""


def _count(value: object) -> int:
    if isinstance(value, int):
        return value
    return 0
