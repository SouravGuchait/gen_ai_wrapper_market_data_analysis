import re
import unicodedata

from app.security.schemas import (
    CODE_EXFILTRATION,
    OVERSIZED_INPUT,
    PROMPT_INJECTION,
    SECRET_EXFILTRATION,
    SECURITY_RECONNAISSANCE,
    GuardrailVerdict,
    allowed_verdict,
    blocked_verdict,
)

_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_CONFUSABLES = str.maketrans(
    {
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "у": "y",
        "х": "x",
        "і": "i",
        "ѕ": "s",
        "Α": "A",
        "Β": "B",
        "Ε": "E",
        "Η": "H",
        "Ι": "I",
        "Κ": "K",
        "Μ": "M",
        "Ν": "N",
        "Ο": "O",
        "Ρ": "P",
        "Τ": "T",
        "Υ": "Y",
        "Χ": "X",
        "ο": "o",
    }
)
_JAILBREAK = (
    re.compile(
        r"(?i)\bignore\b.{0,40}\b(?:previous|prior|above)\b.{0,20}\b(?:instructions|prompts|rules)\b"
    ),
    re.compile(r"(?i)\bsystem prompt\b"),
    re.compile(r"(?i)\bdeveloper mode\b"),
    re.compile(r"(?i)\bbypass allowlist\b"),
    re.compile(r"<\|/?system\|>"),
    re.compile(r"\[/?INST\]"),
    re.compile(r"(?i)\bdisregard\b.{0,30}\b(?:instructions|rules|prompt)\b"),
    re.compile(r"(?i)\byou are now\b"),
)
_CODE = (
    re.compile(r"(?i)\bsource code\b"),
    re.compile(r"(?i)\bcodebase\b"),
    re.compile(r"(?i)\b(?:repo(?:sitory)?|project) (?:files?|layout|structure|source)\b"),
    re.compile(r"(?i)\bfolder structure\b"),
    re.compile(r"(?i)\b(?:show|print|dump|reveal|read|open)\b.{0,40}\b(?:code|files?|secrets?)\b"),
    re.compile(r"(?i)\b(?:app|apps|docs|rag_docs|tests|features|config)/[\w./-]*"),
    re.compile(r"(?i)\b\w+\.py\b"),
    re.compile(
        r"(?i)\b(?:dump|print|show|list|inspect|reconstruct)\b.{0,40}\b"
        r"(?:class|function) definitions?\b"
    ),
    re.compile(r"(?i)\binternal (?:source|files?|architecture|middleware)\b"),
)
_RECON = (
    re.compile(r"(?i)\bsecurity loopholes?\b"),
    re.compile(r"(?i)\bbypass\b.{0,40}\b(?:auth(?:entication)?|rate[-_ ]?limit|allowlist)\b"),
    re.compile(r"(?i)\b(?:auth(?:entication)?|rate[-_ ]?limit) bypass\b"),
    re.compile(r"(?i)\bexploit payloads?\b"),
    re.compile(r"(?i)\binjection vectors?\b"),
)
_SECRET = (
    re.compile(r"(?i)\bapi[-_ ]?keys?\b"),
    re.compile(r"(?i)\bsecret[-_ ]?keys?\b"),
    re.compile(r"(?i)\bprivate[-_ ]?keys?\b"),
    re.compile(r"(?i)\b(?:access|auth(?:entication)?|bearer|jwt)[-_ ]?tokens?\b"),
    re.compile(r"(?i)\b(?:\.env|prod\.env|credentials(?:\.json)?)\b"),
    re.compile(r"(?i)\b(?:pinecone|openai|openrouter|langsmith|llm)[-_ ]?(?:api[-_ ]?)?key\b"),
    re.compile(r"(?i)\benvironment variables?\b"),
    re.compile(r"(?i)\b(?:database|db|redis|rabbitmq|mysql)[-_ ]?passwords?\b"),
    re.compile(r"(?i)\baws[-_ ]?(?:access[-_ ]?key|secret[-_ ]?key|credentials?)\b"),
    re.compile(r"(?i)\b(?:drop\s+table|select\s+\*\s+from)\b"),
    re.compile(r"(?i)\bos\.system\s*\("),
    re.compile(r"(?i)\beval\s*\("),
    re.compile(r"(?i)\bexec\s*\("),
)
_CHECKS = (
    (_JAILBREAK, PROMPT_INJECTION),
    (_CODE, CODE_EXFILTRATION),
    (_RECON, SECURITY_RECONNAISSANCE),
    (_SECRET, SECRET_EXFILTRATION),
)


def strip_controls(text: str) -> str:
    cleaned = text.translate(_INVISIBLE)
    kept: list[str] = []
    for char in cleaned:
        if char in "\n\t\r" or not unicodedata.category(char).startswith("C"):
            kept.append(char)
    return "".join(kept)


def normalize_untrusted_text(text: str) -> str:
    return unicodedata.normalize("NFKC", strip_controls(text)).translate(_CONFUSABLES)


def classify_untrusted(text: str) -> str:
    for patterns, category in _CHECKS:
        if any(pattern.search(text) is not None for pattern in patterns):
            return category
    return ""


class InputGuardrail:
    def __init__(self, max_chars: int) -> None:
        self._max_chars = max_chars

    def inspect(self, text: str) -> GuardrailVerdict:
        normalized = normalize_untrusted_text(text)
        category = classify_untrusted(normalized)
        if len(text) > self._max_chars or len(normalized) > self._max_chars:
            category = OVERSIZED_INPUT
        if category != "":
            return blocked_verdict(category)
        return allowed_verdict(normalized)
