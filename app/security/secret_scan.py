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
_INTERNAL_PATH = "[internal path removed]"
_EXPOSED_PATTERNS = (
    re.compile(r"(?i)\b(?:GET|POST|PATCH|PUT|DELETE)\s+/api/v1/\S+"),
    re.compile(r"(?i)/api/v1/analytics/\S+"),
    re.compile(
        r"(?i)\b(?:mysql|redis|rediss|amqp|amqps|postgres|postgresql|mongodb)"
        r"(?:\+[a-z0-9]+)?://\S+"
    ),
    re.compile(r"\b(?:vpc|subnet|nat)-[0-9a-fA-F]{8,17}\b"),
    re.compile(r"\bi-0[0-9a-fA-F]{7,16}\b"),
    re.compile(r"(?im)^Traceback \(most recent call last\):(?:\n[^\n]*){0,12}"),
    re.compile(r'(?im)^\s*File "[^"]+", line \d+.*$'),
)
_REPO_PATH = re.compile(
    r"(?i)(?:\b(?:app|apps|docs|rag_docs|features|config|tests|scripts)/[\w./-]*"
    r"|\b[\w.-]+\.(?:py|toml|yml|yaml|env|pem|key|sh|ipynb|png|jpg|svg)\b"
    r"|\.env\b"
    r"|\b(?:README|AGENTS|ARCHITECTURE|FEATURE_\d+[A-Z]*)\.md\b)"
)
_TREE_LINE = re.compile(r"(?m)^[ \t]*[│├└].*$")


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


def redact_exposed_text(text: str) -> str:
    redacted = redact_secrets(text)
    for pattern in _EXPOSED_PATTERNS:
        redacted = pattern.sub(_REDACTED, redacted)
    without_paths = _REPO_PATH.sub(_INTERNAL_PATH, redacted)
    return _TREE_LINE.sub(_INTERNAL_PATH, without_paths)
