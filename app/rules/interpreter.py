import logging
import time
from dataclasses import dataclass, replace
from typing import ClassVar, Literal, Protocol

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.llm.exceptions import (
    InvalidStructuredOutput,
    LLMError,
    LocalRateLimitError,
    TransientLLMError,
)
from app.llm.rate_limit import RateLimiter
from app.llm.schemas import GenerationConfig, TokenUsage
from app.prompts.registry import render_prompt
from app.prompts.rule_interpreter import RULE_INTERPRETER
from app.retrieval.exceptions import RetrievalError
from app.rules.allowlist import AllowlistStatus, SchemaAllowlist
from app.rules.history import ApprovedSnapshot, ConfigurationDraft, DjangoRuleHistory
from app.rules.payload import normalize_description
from app.rules.schemas import CompiledConfig, CompiledRuleItem, RuleSearchHit
from app.rules.service import RuleContextSearchService
from app.security.exceptions import GuardrailBlocked
from app.security.pipeline import GuardrailPipeline

logger = logging.getLogger(__name__)

InterpretStatus = Literal["candidate", "ambiguous", "unsupported", "invalid_schema", "failed"]
ResolutionSource = Literal[
    "mysql_approved_cache",
    "pinecone_approved_cache",
    "llm_generated",
    "",
]
_REUSE_PROMPT = "Reusing your existing approved validation rules."
_SCHEMA_ISSUE = "The compiled rule did not match the schema."
_MODEL_ISSUE = "The model did not complete the interpretation."
_GUARD_ISSUE = "Compiled rule text was rejected by the output guardrail."
GeneratedKind = Literal["ok", "invalid_schema", "failed", "stop"]


class StructuredCompiler(Protocol):
    provider_name: str
    model_id: str

    async def generate_structured_result[T: BaseModel](
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        schema: type[T],
    ) -> tuple[T, TokenUsage]: ...


class RuleModel(Protocol):
    limiter: RateLimiter
    temperature: float
    max_output_tokens: int
    timeout_seconds: float
    max_retries: int
    similarity_threshold: float

    def compiler(self) -> StructuredCompiler: ...


class InterpretedRuleDocument(BaseModel):
    """Structured compilation. outcome is candidate only when the rules are complete."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    outcome: Literal["candidate", "ambiguous", "unsupported"]
    issues: list[str] = Field(default_factory=list)
    schema_version: int = 0
    asset_type: str = ""
    rules: list[CompiledRuleItem] = Field(default_factory=list)


@dataclass(frozen=True)
class InterpretCall:
    user_id: str
    configuration_id: str
    authorization: str
    request_id: str


@dataclass(frozen=True)
class RuleInterpretResult:
    configuration_id: str
    asset_type: str
    version: int
    status: InterpretStatus
    is_new_rule: bool
    resolution_source: ResolutionSource
    prompt_message: str
    compiled_config: CompiledConfig
    include_config: bool
    issues: tuple[str, ...]
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    model_id: str = ""
    prompt_version: str = ""


@dataclass(frozen=True)
class _Generated:
    parsed: InterpretedRuleDocument | None
    usage: TokenUsage
    kind: GeneratedKind
    model_id: str


@dataclass(frozen=True)
class _Attempt:
    result: RuleInterpretResult
    usage: TokenUsage
    stop: bool
    model_id: str


def _redact_trace_inputs(inputs: dict[str, object]) -> dict[str, object]:
    call = inputs.get("call")
    if not isinstance(call, InterpretCall):
        return {"request": "redacted"}
    return {
        "user_id": call.user_id,
        "configuration_id": call.configuration_id,
        "request_id": call.request_id,
    }


def _redact_trace_output(result: object) -> dict[str, str | int | bool]:
    if not isinstance(result, RuleInterpretResult):
        return {"status": "unavailable"}
    return {
        "configuration_id": result.configuration_id,
        "resolution_source": result.resolution_source,
        "is_new_rule": result.is_new_rule,
        "status": result.status,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "total_tokens": result.total_tokens,
    }


class RuleInterpreterService:
    """Reuse an approved rule or compile a candidate. This does not approve or index it."""

    def __init__(
        self,
        history: DjangoRuleHistory,
        guard: GuardrailPipeline,
        search: RuleContextSearchService,
        model: RuleModel,
    ) -> None:
        self._history = history
        self._guard = guard
        self._search = search
        self._model = model

    @traceable(
        name="rule_interpret",
        run_type="chain",
        process_inputs=_redact_trace_inputs,
        process_outputs=_redact_trace_output,
    )
    async def interpret(self, call: InterpretCall) -> RuleInterpretResult:
        result = await self._resolve(call)
        self._audit(call, result)
        return result

    @traceable(
        name="rule_compile_once",
        run_type="chain",
        process_inputs=_redact_trace_inputs,
        process_outputs=_redact_trace_output,
    )
    async def compile_once(self, call: InterpretCall) -> RuleInterpretResult:
        """One cache lookup and at most one model call. The graph owns retries."""
        draft = await self._history.read(call.configuration_id, call.authorization)
        description = self._guard.screen_input(draft.description, call.request_id, call.user_id)
        if description.strip() == "":
            result = _stopped(draft, "ambiguous", ("Provide a validation description.",))
            self._audit(call, result)
            return result
        result = await self._compile_once_with_schema(draft, description, call)
        self._audit(call, result)
        return result

    async def _compile_once_with_schema(
        self,
        draft: ConfigurationDraft,
        description: str,
        call: InterpretCall,
    ) -> RuleInterpretResult:
        allowlist = await self._history.schema(draft.asset_type, call.authorization)
        cached = match_approved(draft, description, allowlist)
        if cached is not None:
            return _reuse(draft, cached.version, cached.compiled, "mysql_approved_cache")
        searched = await self._from_pinecone(draft, description, allowlist, call)
        if searched is not None:
            return searched
        attempt = await self._one_attempt(draft, description, allowlist, call)
        return _with_usage(attempt.result, attempt.usage, attempt.model_id)

    def _audit(self, call: InterpretCall, result: RuleInterpretResult) -> None:
        logger.info(
            "rule_interpret request_id=%s user_id=%s configuration_id=%s "
            "resolution_source=%s is_new_rule=%s status=%s input_tokens=%d "
            "output_tokens=%d total_tokens=%d model=%s prompt_version=%s",
            call.request_id,
            call.user_id,
            result.configuration_id,
            result.resolution_source,
            result.is_new_rule,
            result.status,
            result.input_tokens,
            result.output_tokens,
            result.total_tokens,
            result.model_id,
            result.prompt_version,
        )
        self._remember(call, result)

    async def _resolve(self, call: InterpretCall) -> RuleInterpretResult:
        draft = await self._history.read(call.configuration_id, call.authorization)
        description = self._guard.screen_input(draft.description, call.request_id, call.user_id)
        if description.strip() == "":
            return _stopped(draft, "ambiguous", ("Provide a validation description.",))
        return await self._with_schema(draft, description, call)

    async def _with_schema(
        self,
        draft: ConfigurationDraft,
        description: str,
        call: InterpretCall,
    ) -> RuleInterpretResult:
        allowlist = await self._history.schema(draft.asset_type, call.authorization)
        cached = match_approved(draft, description, allowlist)
        if cached is not None:
            return _reuse(draft, cached.version, cached.compiled, "mysql_approved_cache")
        searched = await self._from_pinecone(draft, description, allowlist, call)
        if searched is not None:
            return searched
        return await self._compile(draft, description, allowlist, call)

    async def _from_pinecone(
        self,
        draft: ConfigurationDraft,
        description: str,
        allowlist: SchemaAllowlist,
        call: InterpretCall,
    ) -> RuleInterpretResult | None:
        hits = await self._search_hits(draft, description, call)
        return _pinecone_result(
            draft,
            description,
            allowlist,
            hits,
            self._model.similarity_threshold,
        )

    async def _search_hits(
        self,
        draft: ConfigurationDraft,
        description: str,
        call: InterpretCall,
    ) -> list[RuleSearchHit]:
        try:
            return await self._search.search_similar_approved_rules(
                call.user_id,
                draft.asset_type,
                description,
            )
        except RetrievalError:
            logger.info(
                "rule_interpret_pinecone_skipped request_id=%s configuration_id=%s",
                call.request_id,
                draft.configuration_id,
            )
            return []

    async def _compile(
        self,
        draft: ConfigurationDraft,
        description: str,
        allowlist: SchemaAllowlist,
        call: InterpretCall,
    ) -> RuleInterpretResult:
        last = _stopped(draft, "failed", ("The rule could not be compiled.",))
        usage = TokenUsage()
        model_id = ""
        for _attempt in range(self._model.max_retries + 1):
            attempt = await self._one_attempt(draft, description, allowlist, call)
            usage = attempt.usage
            model_id = attempt.model_id
            last = attempt.result
            if attempt.stop:
                break
        return _with_usage(last, usage, model_id)

    async def _one_attempt(
        self,
        draft: ConfigurationDraft,
        description: str,
        allowlist: SchemaAllowlist,
        call: InterpretCall,
    ) -> _Attempt:
        rendered = render_prompt(
            RULE_INTERPRETER,
            {
                "instruction": description,
                "schema_summary": allowlist.summary(),
                "allowed_operations": allowlist.operations(),
            },
        )
        generated = await self._generate(
            call.user_id, rendered.system_message, rendered.user_message
        )
        result = self._from_generated(draft, generated, allowlist, call)
        return _Attempt(
            result, generated.usage, _should_stop(generated, result), generated.model_id
        )

    async def _generate(self, user_id: str, system_message: str, user_message: str) -> _Generated:
        if not self._model.limiter.allow(user_id, time.monotonic()):
            raise LocalRateLimitError("Too many LLM requests")
        compiler = self._model.compiler()
        parsed: InterpretedRuleDocument | None = None
        usage = TokenUsage()
        kind: GeneratedKind = "ok"
        try:
            parsed, usage = await compiler.generate_structured_result(
                system_message=system_message,
                user_message=user_message,
                config=GenerationConfig(
                    temperature=self._model.temperature,
                    max_output_tokens=self._model.max_output_tokens,
                    timeout_seconds=self._model.timeout_seconds,
                ),
                schema=InterpretedRuleDocument,
            )
        except InvalidStructuredOutput:
            kind = "invalid_schema"
        except TransientLLMError:
            kind = "failed"
        except LLMError:
            kind = "stop"
        if kind != "ok":
            parsed = None
        return _Generated(parsed, usage, kind, compiler.model_id)

    def _from_generated(
        self,
        draft: ConfigurationDraft,
        generated: _Generated,
        allowlist: SchemaAllowlist,
        call: InterpretCall,
    ) -> RuleInterpretResult:
        if generated.parsed is None:
            return _model_failure(draft, generated.kind)
        return self._decide(draft, generated.parsed, allowlist, call)

    def _decide(
        self,
        draft: ConfigurationDraft,
        parsed: InterpretedRuleDocument,
        allowlist: SchemaAllowlist,
        call: InterpretCall,
    ) -> RuleInterpretResult:
        stopped = _outcome_stop(draft, parsed)
        if stopped is not None:
            return stopped
        return self._candidate(draft, parsed, allowlist, call)

    def _candidate(
        self,
        draft: ConfigurationDraft,
        parsed: InterpretedRuleDocument,
        allowlist: SchemaAllowlist,
        call: InterpretCall,
    ) -> RuleInterpretResult:
        config = CompiledConfig(
            schema_version=allowlist.schema_version,
            asset_type=allowlist.asset_type,
            rules=list(parsed.rules),
        )
        verdict = allowlist.verdict(config)
        if verdict.status != "ok":
            return _stopped(draft, _interpret_status(verdict.status), verdict.issues)
        guarded = self._guard_config(draft, config, call)
        if guarded is not None:
            return guarded
        return _fresh(draft, config)

    def _guard_config(
        self,
        draft: ConfigurationDraft,
        config: CompiledConfig,
        call: InterpretCall,
    ) -> RuleInterpretResult | None:
        reason = _guard_reason(self._guard, config, call.request_id, call.user_id)
        if reason == "":
            return None
        return _stopped(draft, "invalid_schema", (reason,))

    def _remember(self, call: InterpretCall, result: RuleInterpretResult) -> None:
        run_tree = get_current_run_tree()
        if run_tree is None:
            return
        run_tree.metadata["request_id"] = call.request_id
        run_tree.metadata["configuration_id"] = result.configuration_id
        run_tree.metadata["resolution_source"] = result.resolution_source
        run_tree.metadata["is_new_rule"] = result.is_new_rule
        run_tree.metadata["status"] = result.status
        run_tree.metadata["input_tokens"] = result.input_tokens
        run_tree.metadata["output_tokens"] = result.output_tokens
        run_tree.metadata["total_tokens"] = result.total_tokens


def match_approved(
    draft: ConfigurationDraft,
    description: str,
    allowlist: SchemaAllowlist,
) -> ApprovedSnapshot | None:
    normalized = normalize_description(description)
    ordered = sorted(draft.approved, key=lambda item: item.version, reverse=True)
    for snapshot in ordered:
        if _same_approved(snapshot, normalized, draft.asset_type, allowlist):
            return snapshot
    return None


def _pinecone_result(
    draft: ConfigurationDraft,
    description: str,
    allowlist: SchemaAllowlist,
    hits: list[RuleSearchHit],
    threshold: float,
) -> RuleInterpretResult | None:
    hit = _matching_hit(hits, description, threshold, allowlist)
    if hit is None:
        return None
    config = _parse_hit(hit.compiled_config_json)
    if config is None:
        return None
    return _reuse(draft, hit.version, config, "pinecone_approved_cache")


def _matching_hit(
    hits: list[RuleSearchHit],
    description: str,
    threshold: float,
    allowlist: SchemaAllowlist,
) -> RuleSearchHit | None:
    normalized = normalize_description(description)
    for hit in hits:
        if _reusable(hit, normalized, threshold, allowlist):
            return hit
    return None


def _reusable(
    hit: RuleSearchHit,
    normalized: str,
    threshold: float,
    allowlist: SchemaAllowlist,
) -> bool:
    config = _parse_hit(hit.compiled_config_json)
    return (
        hit.score >= threshold
        and normalize_description(hit.description) == normalized
        and config is not None
        and allowlist.verdict(config).status == "ok"
    )


def _parse_hit(raw: str) -> CompiledConfig | None:
    config = _load_config(raw)
    if config is None or len(config.rules) == 0:
        return None
    return config


def _load_config(raw: str) -> CompiledConfig | None:
    try:
        return CompiledConfig.model_validate_json(raw)
    except ValidationError:
        return None


def _same_approved(
    snapshot: ApprovedSnapshot,
    normalized: str,
    asset_type: str,
    allowlist: SchemaAllowlist,
) -> bool:
    compiled = snapshot.compiled
    text_ok = normalize_description(snapshot.description) == normalized
    asset_ok = compiled.asset_type == asset_type
    version_ok = compiled.schema_version == allowlist.schema_version
    schema_ok = allowlist.verdict(compiled).status == "ok"
    return text_ok and asset_ok and version_ok and schema_ok


def _outcome_stop(
    draft: ConfigurationDraft,
    parsed: InterpretedRuleDocument,
) -> RuleInterpretResult | None:
    if parsed.outcome == "candidate":
        return None
    status: InterpretStatus = "failed"
    issue = "The rule could not be compiled."
    if parsed.outcome == "ambiguous":
        status = "ambiguous"
        issue = "The description needs a threshold or column."
    elif parsed.outcome == "unsupported":
        status = "unsupported"
        issue = "The description needs an operator that is not allowed."
    issues = tuple(parsed.issues) if len(parsed.issues) > 0 else (issue,)
    return _stopped(draft, status, issues)


def _model_failure(draft: ConfigurationDraft, kind: GeneratedKind) -> RuleInterpretResult:
    status: InterpretStatus = "failed"
    issue = _MODEL_ISSUE
    if kind == "invalid_schema":
        status = "invalid_schema"
        issue = _SCHEMA_ISSUE
    return _stopped(draft, status, (issue,))


def _should_stop(generated: _Generated, result: RuleInterpretResult) -> bool:
    if generated.kind == "stop":
        return True
    if generated.kind == "failed":
        return False
    return result.status != "invalid_schema"


def _interpret_status(status: AllowlistStatus) -> InterpretStatus:
    if status == "ambiguous":
        return "ambiguous"
    if status == "unsupported":
        return "unsupported"
    return "invalid_schema"


def _with_usage(
    result: RuleInterpretResult, usage: TokenUsage, model_id: str
) -> RuleInterpretResult:
    return replace(
        result,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        model_id=model_id,
        prompt_version=RULE_INTERPRETER.version,
    )


def _reuse(
    draft: ConfigurationDraft,
    version: int,
    config: CompiledConfig,
    source: ResolutionSource,
) -> RuleInterpretResult:
    return RuleInterpretResult(
        configuration_id=draft.configuration_id,
        asset_type=draft.asset_type,
        version=version,
        status="candidate",
        is_new_rule=False,
        resolution_source=source,
        prompt_message=_REUSE_PROMPT,
        compiled_config=config,
        include_config=True,
        issues=(),
    )


def _fresh(draft: ConfigurationDraft, config: CompiledConfig) -> RuleInterpretResult:
    label = draft.asset_type.upper()
    return RuleInterpretResult(
        configuration_id=draft.configuration_id,
        asset_type=draft.asset_type,
        version=draft.version,
        status="candidate",
        is_new_rule=True,
        resolution_source="llm_generated",
        prompt_message=(
            f"Found new rules — I have interpreted them for your {label} files. "
            "Is this the rule schema you intended?"
        ),
        compiled_config=config,
        include_config=True,
        issues=(),
    )


def _stopped(
    draft: ConfigurationDraft,
    status: InterpretStatus,
    issues: tuple[str, ...],
) -> RuleInterpretResult:
    return RuleInterpretResult(
        configuration_id=draft.configuration_id,
        asset_type=draft.asset_type,
        version=draft.version,
        status=status,
        is_new_rule=False,
        resolution_source="",
        prompt_message="",
        compiled_config=CompiledConfig(),
        include_config=False,
        issues=issues,
    )


def _guard_reason(
    guard: GuardrailPipeline, config: CompiledConfig, request_id: str, user_id: str
) -> str:
    reason = _rejected_rule(guard, config, request_id, user_id)
    if reason != "":
        return reason
    return _rejected_text(guard, config, request_id, user_id)


def _rejected_rule(
    guard: GuardrailPipeline,
    config: CompiledConfig,
    request_id: str,
    user_id: str,
) -> str:
    for rule in config.rules:
        verdict = guard.check_rule(
            rule.column, rule.operator, config.asset_type, request_id, user_id
        )
        if not verdict.allowed:
            return _GUARD_ISSUE
    return ""


def _rejected_text(
    guard: GuardrailPipeline,
    config: CompiledConfig,
    request_id: str,
    user_id: str,
) -> str:
    rendered = config.model_dump_json()
    cleaned = rendered
    try:
        cleaned = guard.screen_output(rendered, request_id, user_id)
    except GuardrailBlocked:
        return _GUARD_ISSUE
    if cleaned != rendered:
        return _GUARD_ISSUE
    return ""
