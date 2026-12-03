from typing import TypedDict

from langchain_core.runnables import RunnableConfig


class WorkflowState(TypedDict):
    """Checkpointed workflow fields. Authorization is not part of this state."""

    conversation_id: str
    user_id: str
    request_id: str
    current_user_question: str
    detected_intent: str
    selected_tool: str
    validated_tool_arguments: str
    tool_execution_status: str
    sanitized_tool_result: str
    response_text: str
    source_metadata: str
    error_information: str
    workflow_step_count: int
    rule_retry_count: int
    tool_execution_count: int
    route: str
    configuration_id: str


def blank_state() -> WorkflowState:
    return {
        "conversation_id": "",
        "user_id": "",
        "request_id": "",
        "current_user_question": "",
        "detected_intent": "",
        "selected_tool": "",
        "validated_tool_arguments": "",
        "tool_execution_status": "",
        "sanitized_tool_result": "",
        "response_text": "",
        "source_metadata": "",
        "error_information": "",
        "workflow_step_count": 0,
        "rule_retry_count": 0,
        "tool_execution_count": 0,
        "route": "",
        "configuration_id": "",
    }


def checkpoint_thread(user_id: str, conversation_id: str, request_id: str) -> str:
    conversation = conversation_id if conversation_id != "" else request_id
    return f"{user_id}:{conversation}"


def read_authorization(config: RunnableConfig) -> str:
    configurable = config.get("configurable", {})
    token = configurable.get("authorization", "")
    if isinstance(token, str):
        return token
    return ""


def clean_text(text: str, config: RunnableConfig) -> str:
    secret = read_authorization(config)
    if secret == "":
        return text
    cleaned = text.replace(secret, "")
    return cleaned.replace(f"Bearer {secret}", "")


def mark_node(state: WorkflowState, node: str) -> str:
    current = state["source_metadata"]
    if current == "":
        return node
    return f"{current}>{node}"


def advance_or_stop(state: WorkflowState, limit: int) -> tuple[int, bool]:
    count = state["workflow_step_count"] + 1
    return count, count > limit


def state_from(result: object) -> WorkflowState:
    state = blank_state()
    if not isinstance(result, dict):
        return state
    state["conversation_id"] = _text(result.get("conversation_id"))
    state["user_id"] = _text(result.get("user_id"))
    state["request_id"] = _text(result.get("request_id"))
    state["current_user_question"] = _text(result.get("current_user_question"))
    state["detected_intent"] = _text(result.get("detected_intent"))
    state["selected_tool"] = _text(result.get("selected_tool"))
    state["validated_tool_arguments"] = _text(result.get("validated_tool_arguments"))
    state["tool_execution_status"] = _text(result.get("tool_execution_status"))
    state["sanitized_tool_result"] = _text(result.get("sanitized_tool_result"))
    state["response_text"] = _text(result.get("response_text"))
    state["source_metadata"] = _text(result.get("source_metadata"))
    state["error_information"] = _text(result.get("error_information"))
    state["workflow_step_count"] = _count(result.get("workflow_step_count"))
    state["rule_retry_count"] = _count(result.get("rule_retry_count"))
    state["tool_execution_count"] = _count(result.get("tool_execution_count"))
    state["route"] = _text(result.get("route"))
    state["configuration_id"] = _text(result.get("configuration_id"))
    return state


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    return ""


def _count(value: object) -> int:
    if isinstance(value, int):
        return value
    return 0


def stopped_state(state: WorkflowState, count: int, node: str) -> dict[str, str | int]:
    return {
        "workflow_step_count": count,
        "route": "stop",
        "error_information": "Workflow step limit reached.",
        "response_text": "The workflow stopped because it reached the step limit.",
        "tool_execution_status": "stopped",
        "source_metadata": mark_node(state, node),
    }
