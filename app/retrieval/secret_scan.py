import re

_SECRET_PATTERNS = (
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    re.compile(r"xai-[A-Za-z0-9]{20,}"),
    re.compile(r"sk-or-[A-Za-z0-9_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"pcsk_[A-Za-z0-9]{20,}"),
    re.compile(r"lsv2_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
)
_PRIVATE_KEY_MARKERS = (
    "BEGIN PRIVATE KEY",
    "BEGIN RSA PRIVATE KEY",
    "BEGIN OPENSSH PRIVATE KEY",
)
_REDACTED = "[redacted]"


def contains_secrets(text: str) -> bool:
    if any(marker in text for marker in _PRIVATE_KEY_MARKERS):
        return True
    return any(pattern.search(text) is not None for pattern in _SECRET_PATTERNS)


def redact_secrets(text: str) -> str:
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub(_REDACTED, redacted)
    if any(marker in redacted for marker in _PRIVATE_KEY_MARKERS):
        return _REDACTED
    return redacted
