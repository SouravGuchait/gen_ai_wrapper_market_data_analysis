import hashlib
from datetime import UTC, datetime
from pathlib import Path

from app.retrieval.access import PUBLIC_SCOPE, PUBLIC_SOURCES, STAFF_SCOPE
from app.retrieval.exceptions import SensitiveContentError, SourceNotApproved
from app.retrieval.schemas import LoadedDocument
from app.security.secret_scan import contains_secrets

_SOURCE_TYPE = "markdown"
_MAX_DOCUMENT_BYTES = 1_048_576
_KNOWN_IDS: dict[str, tuple[str, str]] = {
    "rag_docs/ARCHITECTURE.md": ("architecture", "architecture"),
    "rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md": (
        "genai-api-fargate-context",
        "django-context",
    ),
    "rag_docs/SELF_IMPROVEMENT.md": ("self-improvement", "self-improvement"),
    "rag_docs/ANALYTICS_BUSINESS_LOGIC.md": ("analytics-business-logic", "analytics"),
    "rag_docs/RETRIEVAL_AND_CACHE.md": ("retrieval-and-cache", "retrieval"),
    "rag_docs/MARKET_DATA_CONTEXT.md": ("market-data-context", "market-data"),
    "rag_docs/VALIDATION_RULE_GUIDE.md": ("validation-rule-guide", "validation"),
    "rag_docs/USER_ANALYTICS_GUIDANCE.md": ("user-analytics-guidance", "analytics-guidance"),
    "rag_docs/PORTFOLIO_AND_CATALOUGE_GUIDE.md": ("portfolio-and-catalogue", "portfolio"),
}
_BLOCKED_PARTS = frozenset({".git", ".venv", "features", "logs"})
_BLOCKED_SUFFIXES = (".env", ".pem", ".key", ".sql", ".p12", ".pfx", ".crt")
_BLOCKED_NAMES = frozenset(
    {".env", "prod.env", "credentials", "credentials.json", "id_rsa", "id_ed25519"}
)


class ApprovedDocumentLoader:
    def __init__(self, root: Path, approved_sources: tuple[str, ...]) -> None:
        self._root: Path = root.resolve()
        self._approved: tuple[str, ...] = approved_sources

    @property
    def sources(self) -> tuple[str, ...]:
        return self._approved

    def load(self, relative_path: str) -> LoadedDocument:
        relative = _normalize_relative(relative_path)
        if relative not in self._approved:
            raise SourceNotApproved("Source is not an approved knowledge document")
        path = self._resolved(relative)
        _reject_blocked(relative)
        if not path.is_file():
            raise SourceNotApproved("Approved source is missing")
        payload = path.read_bytes()
        if len(payload) > _MAX_DOCUMENT_BYTES:
            raise SourceNotApproved("Approved source exceeds the size limit")
        text = payload.decode("utf-8")
        if contains_secrets(text):
            raise SensitiveContentError("Document failed the sensitive information scan")
        document_id, document_type = _identity(relative)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        updated = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat()
        return LoadedDocument(
            document_id=document_id,
            document_name=path.name,
            document_type=document_type,
            source_path=relative,
            source_type=_SOURCE_TYPE,
            text=text,
            content_hash=digest,
            updated_at=updated,
            access_scope=PUBLIC_SCOPE if relative in PUBLIC_SOURCES else STAFF_SCOPE,
        )

    def _resolved(self, relative: str) -> Path:
        candidate = (self._root / relative).resolve()
        if not candidate.is_relative_to(self._root):
            raise SourceNotApproved("Source is not an approved knowledge document")
        return candidate


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_approved_sources(raw: str) -> tuple[str, ...]:
    parts = [_normalize_relative(item) for item in raw.split(",")]
    return tuple(item for item in parts if item != "")


def _identity(relative: str) -> tuple[str, str]:
    mapped = _KNOWN_IDS.get(relative)
    if mapped is not None:
        return mapped
    slug = relative.rsplit(".", 1)[0].replace("/", "-").lower()
    return slug, "documentation"


def _normalize_relative(value: str) -> str:
    cleaned = value.strip().strip("\"'").replace("\\", "/")
    return cleaned.lstrip("./")


def _reject_blocked(relative: str) -> None:
    lowered = relative.lower()
    name = lowered.rsplit("/", 1)[-1]
    if name in _BLOCKED_NAMES or lowered.endswith(_BLOCKED_SUFFIXES):
        raise SourceNotApproved("Source is not an approved knowledge document")
    parts = frozenset(lowered.split("/"))
    if len(parts & _BLOCKED_PARTS) > 0:
        raise SourceNotApproved("Source is not an approved knowledge document")
    if not lowered.endswith(".md"):
        raise SourceNotApproved("Source is not an approved knowledge document")
