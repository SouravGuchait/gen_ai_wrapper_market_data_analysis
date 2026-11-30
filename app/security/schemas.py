from pydantic import BaseModel

from app.security.exceptions import BLOCKED_REASON

OVERSIZED_INPUT = "oversized_input"
PROMPT_INJECTION = "prompt_injection"
CODE_EXFILTRATION = "code_exfiltration"
SECURITY_RECONNAISSANCE = "security_reconnaissance"
SECRET_EXFILTRATION = "secret_exfiltration"


class GuardrailVerdict(BaseModel):
    allowed: bool
    threat_category: str
    reason: str
    sanitized_text: str | None


class SanitizedPayload(BaseModel):
    text: str
    injection_detected: bool


def allowed_verdict(text: str) -> GuardrailVerdict:
    return GuardrailVerdict(
        allowed=True,
        threat_category="",
        reason="",
        sanitized_text=text,
    )


def blocked_verdict(threat_category: str) -> GuardrailVerdict:
    return GuardrailVerdict(
        allowed=False,
        threat_category=threat_category,
        reason=BLOCKED_REASON,
        sanitized_text=None,
    )
