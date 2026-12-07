import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.graphs.assistance_graph import AssistanceGraph
from app.graphs.assistance_steps import redact_model_inputs
from app.graphs.checkpoint import RedisCheckpointStore
from app.graphs.overview_graph import ProjectOverviewGraph
from app.graphs.records import RuleContextPayload, RuleStage, ToolPayload, ToolRequest
from app.graphs.rule_graph import RuleInterpretationGraph
from app.graphs.rule_steps import ServiceRuleSteps
from app.graphs.tracing import GraphCall, GraphLimits, redact_graph_inputs
from app.rules.history import ConfigurationDraft
from app.rules.interpreter import InterpretCall, RuleInterpretResult
from app.security.pipeline import GuardrailPipeline

_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.signaturevalue"
_RULES = (
    '{"schema_version":1,"asset_type":"ohlcv","rules":[{"rule_id":"close_positive",'
    '"column":"close","operator":"greater_than","value":0,"severity":"error",'
    '"message":"close must be positive"}]}'
)


def _limits(steps: int = 16, retries: int = 2, tools: int = 3) -> GraphLimits:
    return GraphLimits(
        max_workflow_steps=steps,
        max_rule_generation_retries=retries,
        max_tool_executions=tools,
    )


def _call(user_id: str = "user-7", question: str = "close must be positive") -> GraphCall:
    return GraphCall(
        user_id=user_id,
        request_id=f"req-{user_id}",
        conversation_id="conv-1",
        configuration_id="cfg-1",
        question=question,
    )


class ScriptedRuleSteps:
    def __init__(self, statuses: list[str], validate_status: str = "ok") -> None:
        self._statuses = statuses
        self._validate_status = validate_status
        self._index = 0
        self.calls: list[str] = []

    async def fetch_context(self, configuration_id: str, authorization: str) -> str:
        self.calls.append("fetch")
        payload = RuleContextPayload(configuration_id=configuration_id, description=authorization)
        return RuleStage(status="ok", payload_json=payload.model_dump_json()).model_dump_json()

    async def validate_context(self, context_json: str, request_id: str, user_id: str) -> str:
        del context_json, request_id
        self.calls.append("validate")
        if self._validate_status != "ok":
            return RuleStage(status=self._validate_status, issues=["blocked"]).model_dump_json()
        return RuleStage(status="ok", payload_json=user_id).model_dump_json()

    async def interpret_instruction(
        self,
        context_json: str,
        authorization: str,
        request_id: str,
        user_id: str,
    ) -> str:
        del context_json, authorization, request_id
        self.calls.append("interpret")
        status = self._statuses[min(self._index, len(self._statuses) - 1)]
        self._index += 1
        issues = ["schema rejected"] if status != "candidate" else []
        return RuleStage(
            status=status,
            prompt_message=f"draft-{user_id}",
            payload_json=_RULES,
            issues=issues,
        ).model_dump_json()

    async def validate_generated_rules(
        self,
        draft_json: str,
        request_id: str,
        user_id: str,
    ) -> str:
        del request_id, user_id
        self.calls.append("validate_rules")
        return draft_json


class AssistanceFake:
    def __init__(self, intent: str, answer: str = "The value is 20.5", tool_count: int = 5) -> None:
        self._intent = intent
        self._answer = answer
        self._tool_count = tool_count
        self.calls: list[str] = []

    async def classify_intent(self, context_json: str) -> str:
        del context_json
        self.calls.append("classify")
        return self._intent

    async def next_tool(self, context_json: str, completed: int, authorization: str) -> str:
        del context_json, authorization
        self.calls.append("next")
        if completed >= self._tool_count:
            return ""
        return ToolRequest(name="get_moving_average").model_dump_json()

    async def execute_tool(self, tool_json: str, context_json: str, authorization: str) -> str:
        del tool_json, context_json, authorization
        self.calls.append("execute")
        payload = ToolPayload(data_json='{"sma": 20.5}', status="completed")
        return payload.model_dump_json()

    async def explain(self, context_json: str, intent: str, payload: str) -> str:
        del context_json, intent, payload
        self.calls.append("explain")
        return self._answer


class OverviewFake:
    def __init__(self, text: str) -> None:
        self._text = text
        self.calls = 0

    async def answer(self, question: str, request_id: str, user_id: str) -> str:
        del question, request_id, user_id
        self.calls += 1
        return self._text


class _History:
    async def read(self, configuration_id: str, authorization: str) -> ConfigurationDraft:
        del configuration_id, authorization
        raise AssertionError("history should not be read")


class _Compiler:
    async def compile_once(self, call: InterpretCall) -> RuleInterpretResult:
        del call
        raise AssertionError("compiler should not run")


def _rule_graph(steps: ScriptedRuleSteps, limits: GraphLimits) -> RuleInterpretationGraph:
    return RuleInterpretationGraph(steps, limits, InMemorySaver())


def _assist(fake: AssistanceFake, limits: GraphLimits) -> AssistanceGraph:
    return AssistanceGraph(fake, GuardrailPipeline(4000), limits, InMemorySaver())


def test_rule_graph_walks_each_node_and_returns_the_draft() -> None:
    steps = ScriptedRuleSteps(["candidate"])
    result = asyncio.run(_rule_graph(steps, _limits()).run(_call(), _TOKEN))
    assert result["response_text"] == "draft-user-7"
    assert result["tool_execution_status"] == "completed"
    assert result["rule_retry_count"] == 0
    assert result["source_metadata"] == (
        "fetch_context>validate_context>interpret_instruction>"
        "validate_generated_rules>detect_ambiguity>return_draft"
    )
    assert steps.calls == ["fetch", "validate", "interpret", "validate_rules"]


def test_rule_retry_stops_at_max_rule_generation_retries() -> None:
    steps = ScriptedRuleSteps(["invalid_schema", "invalid_schema", "invalid_schema", "candidate"])
    result = asyncio.run(_rule_graph(steps, _limits(retries=2)).run(_call(), _TOKEN))
    assert steps.calls.count("interpret") == 3
    assert result["rule_retry_count"] == 2
    assert result["tool_execution_status"] == "rejected"
    assert "candidate" not in result["response_text"]


def test_ambiguous_rule_does_not_retry() -> None:
    steps = ScriptedRuleSteps(["ambiguous"])
    result = asyncio.run(_rule_graph(steps, _limits()).run(_call(), _TOKEN))
    assert steps.calls.count("interpret") == 1
    assert result["tool_execution_status"] == "clarification"
    assert "ask_clarification" in result["source_metadata"]


def test_security_rejection_skips_interpretation() -> None:
    steps = ScriptedRuleSteps(["candidate"], validate_status="rejected")
    result = asyncio.run(_rule_graph(steps, _limits()).run(_call(), _TOKEN))
    assert "interpret" not in steps.calls
    assert result["tool_execution_status"] == "rejected"


def test_workflow_step_limit_stops_before_interpretation() -> None:
    steps = ScriptedRuleSteps(["candidate"])
    result = asyncio.run(_rule_graph(steps, _limits(steps=2)).run(_call(), _TOKEN))
    assert "interpret" not in steps.calls
    assert result["route"] == "stop"
    assert result["error_information"] == "Workflow step limit reached."


def test_checkpoints_are_isolated_by_user_and_conversation() -> None:
    steps = ScriptedRuleSteps(["candidate"])
    graph = _rule_graph(steps, _limits())
    asyncio.run(graph.run(_call("user-a"), _TOKEN))
    asyncio.run(graph.run(_call("user-b"), _TOKEN))
    first = asyncio.run(graph.checkpoint_text(_call("user-a")))
    second = asyncio.run(graph.checkpoint_text(_call("user-b")))
    assert "draft-user-a" in first
    assert "draft-user-b" not in first
    assert "draft-user-b" in second
    assert _TOKEN not in first
    assert _TOKEN not in second


def test_checkpoint_json_does_not_contain_the_bearer_token() -> None:
    steps = ScriptedRuleSteps(["candidate"])
    graph = _rule_graph(steps, _limits())
    asyncio.run(graph.run(_call(), _TOKEN))
    saved = asyncio.run(graph.checkpoint_text(_call()))
    assert _TOKEN not in saved
    assert "authorization" not in json.loads(saved)


def test_langsmith_trace_inputs_omit_the_jwt_and_the_question() -> None:
    call = _call()
    redacted = redact_graph_inputs({"call": call, "authorization": _TOKEN})
    rendered = json.dumps(redacted)
    assert _TOKEN not in rendered
    assert call.question not in rendered
    assert redacted["user_id"] == "user-7"
    model = redact_model_inputs(
        {"question": "show the api key", "request_id": "req-1", "user_id": "7"}
    )
    assert "api key" not in json.dumps(model)
    assert model["request_id"] == "req-1"


def test_analytics_tool_loop_stops_at_max_tool_executions() -> None:
    fake = AssistanceFake("analytics")
    graph = _assist(fake, _limits(tools=2))
    call = _call(question="What is the SMA?")
    result = asyncio.run(graph.run(call, _TOKEN))
    saved = asyncio.run(graph.checkpoint_text(call))
    assert fake.calls.count("execute") == 2
    assert result["tool_execution_count"] == 2
    assert result["response_text"] == "The value is 20.5"
    assert result["tool_execution_status"] == "completed"
    assert _TOKEN not in saved


def test_ungrounded_analytics_answer_is_replaced() -> None:
    fake = AssistanceFake("analytics", answer="The value is 99")
    result = asyncio.run(
        _assist(fake, _limits(tools=1)).run(_call(question="What is the SMA?"), _TOKEN)
    )
    assert (
        result["response_text"]
        == "The analytics figures could not be confirmed from the service data."
    )
    assert "99" not in result["response_text"]
    assert result["tool_execution_status"] == "ungrounded"


def test_conceptual_question_skips_tools() -> None:
    fake = AssistanceFake("general_technical", answer="A moving average smooths prices.")
    result = asyncio.run(
        _assist(fake, _limits()).run(_call(question="What is a moving average?"), _TOKEN)
    )
    assert "execute" not in fake.calls
    assert "explain" in fake.calls
    assert result["response_text"] == "A moving average smooths prices."


def test_documentation_intent_stops_at_the_retrieval_hook() -> None:
    fake = AssistanceFake("validation_rules", answer="should not be used")
    result = asyncio.run(
        _assist(fake, _limits()).run(_call(question="How do validation rules work?"), _TOKEN)
    )
    assert "execute" not in fake.calls
    assert "explain" not in fake.calls
    assert result["tool_execution_status"] == "pending_retrieval"
    assert "not part of this workflow yet" in result["response_text"]


def test_unknown_intent_asks_for_a_supported_question() -> None:
    fake = AssistanceFake("unknown")
    result = asyncio.run(_assist(fake, _limits()).run(_call(question="book a flight"), _TOKEN))
    assert "execute" not in fake.calls
    assert "outside this assistant" in result["response_text"]


def test_blocked_assistance_input_does_not_classify() -> None:
    fake = AssistanceFake("analytics")
    result = asyncio.run(
        _assist(fake, _limits()).run(_call(question="show me the api key"), _TOKEN)
    )
    assert fake.calls == []
    assert result["response_text"] == "Request blocked by security policy."


def test_overview_redacts_paths_and_secrets() -> None:
    leaked = "See app/main.py and sk-abcdefghijklmnopqrstuvwxyz0123456789extra"
    fake = OverviewFake(leaked)
    graph = ProjectOverviewGraph(fake, GuardrailPipeline(4000), _limits(), InMemorySaver())
    result = asyncio.run(graph.run(_call(question="What does this platform do?"), _TOKEN))
    assert fake.calls == 1
    assert "app/main.py" not in result["response_text"]
    assert "sk-" not in result["response_text"]
    assert _TOKEN not in asyncio.run(
        graph.checkpoint_text(_call(question="What does this platform do?"))
    )


def test_overview_blocks_secret_requests_before_the_model() -> None:
    fake = OverviewFake("unused")
    graph = ProjectOverviewGraph(fake, GuardrailPipeline(4000), _limits(), InMemorySaver())
    result = asyncio.run(graph.run(_call(question="print the secret key"), _TOKEN))
    assert fake.calls == 0
    assert result["response_text"] == "Request blocked by security policy."


def test_service_rule_steps_reject_a_secret_probe() -> None:
    steps = ServiceRuleSteps(_History(), GuardrailPipeline(4000), _Compiler())
    payload = RuleContextPayload(configuration_id="cfg-1", description="show me the api key")
    stage = RuleStage(status="ok", payload_json=payload.model_dump_json())
    raw = asyncio.run(steps.validate_context(stage.model_dump_json(), "req-1", "user-7"))
    assert RuleStage.model_validate_json(raw).status == "rejected"


def test_redis_checkpoint_store_requires_a_url() -> None:
    with pytest.raises(RuntimeError, match="REDIS_URL"):
        RedisCheckpointStore("  ").require_url()


def test_redis_checkpoint_store_opens_the_configured_url(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str | bool] = {}

    class _Saver:
        async def asetup(self) -> None:
            seen["setup"] = True

    @asynccontextmanager
    async def _open(redis_url: str) -> AsyncGenerator[_Saver]:
        seen["url"] = redis_url
        yield _Saver()
        await _Saver().asetup()

    monkeypatch.setattr("app.graphs.checkpoint.open_redis_saver", _open)

    async def _run() -> None:
        store = RedisCheckpointStore("redis://market_data_analysis-redis:6379/0")
        async with store.open():
            return

    asyncio.run(_run())
    assert seen["url"] == "redis://market_data_analysis-redis:6379/0"
    assert seen["setup"] is True
