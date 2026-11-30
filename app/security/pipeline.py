import logging

from langsmith.run_helpers import get_current_run_tree

from app.security.context_guard import ContextGuardrail
from app.security.exceptions import GuardrailBlocked
from app.security.input_guard import InputGuardrail
from app.security.output_guard import OutputGuardrail
from app.security.schemas import OVERSIZED_INPUT, GuardrailVerdict, SanitizedPayload

logger = logging.getLogger(__name__)


class GuardrailPipeline:
    def __init__(self, max_prompt_chars: int) -> None:
        self._input = InputGuardrail(max_prompt_chars)
        self._context = ContextGuardrail()
        self._output = OutputGuardrail()

    def screen_input(self, text: str, request_id: str, user_id: str) -> str:
        verdict = self._finish(self._input.inspect(text), request_id, user_id)
        cleaned = verdict.sanitized_text
        if not verdict.allowed or cleaned is None:
            raise GuardrailBlocked(verdict.threat_category or OVERSIZED_INPUT)
        return cleaned

    def sandbox_reference(self, text: str) -> SanitizedPayload:
        return self._context.sandbox(text)

    def screen_output(self, text: str, request_id: str, user_id: str) -> str:
        verdict = self._finish(self._output.inspect(text), request_id, user_id)
        cleaned = verdict.sanitized_text
        if not verdict.allowed or cleaned is None:
            raise GuardrailBlocked(verdict.threat_category or OVERSIZED_INPUT)
        return cleaned

    def public_source(self, source_path: str) -> str:
        return self._output.public_title(source_path)

    def redact_output(self, text: str) -> str:
        return self._output.redact(text)

    def check_tool_name(self, name: str, request_id: str, user_id: str) -> GuardrailVerdict:
        return self._finish(self._output.check_tool_name(name), request_id, user_id)

    def check_rule(
        self,
        column: str,
        operator: str,
        asset_type: str,
        request_id: str,
        user_id: str,
    ) -> GuardrailVerdict:
        verdict = self._output.check_rule(column, operator, asset_type)
        return self._finish(verdict, request_id, user_id)

    def _finish(self, verdict: GuardrailVerdict, request_id: str, user_id: str) -> GuardrailVerdict:
        self._write_trace(verdict)
        if not verdict.allowed:
            logger.info(
                "guardrail_blocked request_id=%s user_id=%s threat_category=%s",
                request_id,
                user_id,
                verdict.threat_category,
            )
        return verdict

    def _write_trace(self, verdict: GuardrailVerdict) -> None:
        run_tree = get_current_run_tree()
        if run_tree is None:
            return
        status = "allowed" if verdict.allowed else "blocked"
        run_tree.metadata["guardrail_status"] = status
        run_tree.metadata["threat_category"] = verdict.threat_category
