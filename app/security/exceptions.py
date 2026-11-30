BLOCKED_REASON = "Request blocked by security policy."


class GuardrailBlocked(Exception):
    """A guardrail rejected the text. The message is safe to return over HTTP."""

    def __init__(self, threat_category: str) -> None:
        self.threat_category = threat_category
        super().__init__(BLOCKED_REASON)
