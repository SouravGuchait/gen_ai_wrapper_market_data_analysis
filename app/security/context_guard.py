from app.security.input_guard import classify_untrusted, normalize_untrusted_text, strip_controls
from app.security.schemas import SanitizedPayload
from app.security.secret_scan import redact_secrets

_OPEN = "<untrusted_reference_data>"
_CLOSE = "</untrusted_reference_data>"


class ContextGuardrail:
    def sandbox(self, text: str) -> SanitizedPayload:
        visible = strip_controls(text)
        cleaned = redact_secrets(visible)
        category = classify_untrusted(normalize_untrusted_text(cleaned))
        wrapped = f"{_OPEN}\n{cleaned}\n{_CLOSE}"
        return SanitizedPayload(text=wrapped, injection_detected=category != "")
