from typing import Protocol

from pydantic import ValidationError

from app.graphs.records import RuleContextPayload, RuleStage
from app.graphs.rule_graph import read_stage
from app.rules.history import ConfigurationDraft
from app.rules.interpreter import InterpretCall, RuleInterpretResult
from app.rules.schemas import CompiledConfig
from app.security.exceptions import GuardrailBlocked
from app.security.pipeline import GuardrailPipeline

_SCHEMA_ISSUE = "The compiled rule did not match the schema."
_EMPTY_ISSUE = "Provide a validation description."
_SECURITY_ISSUE = "Security policy rejected the instruction."


class RuleHistoryReader(Protocol):
    async def read(self, configuration_id: str, authorization: str) -> ConfigurationDraft: ...


class RuleOnceCompiler(Protocol):
    async def compile_once(self, call: InterpretCall) -> RuleInterpretResult: ...


class ServiceRuleSteps:
    """Rule-graph steps backed by the Django history reader and one compile attempt."""

    def __init__(
        self,
        history: RuleHistoryReader,
        guard: GuardrailPipeline,
        compiler: RuleOnceCompiler,
    ) -> None:
        self._history = history
        self._guard = guard
        self._compiler = compiler

    async def fetch_context(self, configuration_id: str, authorization: str) -> str:
        draft = await self._history.read(configuration_id, authorization)
        payload = RuleContextPayload(
            configuration_id=draft.configuration_id,
            asset_type=draft.asset_type,
            version=draft.version,
            description=draft.description,
        )
        return RuleStage(status="ok", payload_json=payload.model_dump_json()).model_dump_json()

    async def validate_context(self, context_json: str, request_id: str, user_id: str) -> str:
        stage = read_stage(context_json)
        payload = _payload(stage)
        if payload.description.strip() == "":
            return _issue("ambiguous", _EMPTY_ISSUE, stage.payload_json)
        try:
            cleaned = self._guard.screen_input(payload.description, request_id, user_id)
        except GuardrailBlocked:
            return _issue("rejected", _SECURITY_ISSUE, "")
        screened = payload.model_copy(update={"description": cleaned})
        return RuleStage(status="ok", payload_json=screened.model_dump_json()).model_dump_json()

    async def interpret_instruction(
        self,
        context_json: str,
        authorization: str,
        request_id: str,
        user_id: str,
    ) -> str:
        payload = _payload(read_stage(context_json))
        result = await self._compiler.compile_once(
            InterpretCall(user_id, payload.configuration_id, authorization, request_id)
        )
        return _from_result(result)

    async def validate_generated_rules(
        self,
        draft_json: str,
        request_id: str,
        user_id: str,
    ) -> str:
        del request_id, user_id
        stage = read_stage(draft_json)
        if stage.status != "candidate":
            return stage.model_dump_json()
        if _rules_present(stage.payload_json):
            return stage.model_dump_json()
        return _issue("invalid_schema", _SCHEMA_ISSUE, "")


def _payload(stage: RuleStage) -> RuleContextPayload:
    try:
        return RuleContextPayload.model_validate_json(stage.payload_json)
    except ValidationError:
        return RuleContextPayload(configuration_id="")


def _rules_present(payload_json: str) -> bool:
    try:
        config = CompiledConfig.model_validate_json(payload_json)
    except ValidationError:
        return False
    return len(config.rules) > 0


def _issue(status: str, issue: str, payload_json: str) -> str:
    return RuleStage(status=status, issues=[issue], payload_json=payload_json).model_dump_json()


def _from_result(result: RuleInterpretResult) -> str:
    payload = ""
    if result.include_config:
        payload = result.compiled_config.model_dump_json()
    stage = RuleStage(
        status=result.status,
        issues=list(result.issues),
        prompt_message=result.prompt_message,
        payload_json=payload,
        is_new_rule=result.is_new_rule,
        resolution_source=result.resolution_source,
    )
    return stage.model_dump_json()
