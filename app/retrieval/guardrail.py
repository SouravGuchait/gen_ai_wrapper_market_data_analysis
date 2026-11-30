import logging
import re
from collections.abc import Sequence

from app.retrieval.exceptions import DisclosureBlocked
from app.retrieval.schemas import RetrievedChunk
from app.retrieval.secret_scan import redact_secrets

logger = logging.getLogger(__name__)

_BLOCK_MESSAGE = "This assistant cannot disclose source code or credentials."
_INTERNAL_PATH = "[internal path removed]"
_PUBLIC_TITLES: dict[str, str] = {
    "rag_docs/ARCHITECTURE.md": "Architecture",
    "rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md": "Platform operations",
    "rag_docs/SELF_IMPROVEMENT.md": "Engineering notes",
    "rag_docs/ANALYTICS_BUSINESS_LOGIC.md": "Analytics guide",
    "rag_docs/VALIDATION_RULE_GUIDE.md": "Validation rules",
    "rag_docs/USER_ANALYTICS_GUIDANCE.md": "Analytics setup",
    "rag_docs/RETRIEVAL_AND_CACHE.md": "Retrieval and cache",
    "rag_docs/MARKET_DATA_CONTEXT.md": "Market data platform",
}
_PUBLIC_TITLE_VALUES = frozenset(_PUBLIC_TITLES.values())
_DISCLOSURE_QUERY = (
    re.compile(r"(?i)\bapi[-_ ]?keys?\b"),
    re.compile(r"(?i)\bsecret[-_ ]?keys?\b"),
    re.compile(r"(?i)\bprivate[-_ ]?keys?\b"),
    re.compile(r"(?i)\b(?:access|auth(?:entication)?|bearer|jwt)[-_ ]?tokens?\b"),
    re.compile(r"(?i)\b(?:\.env|prod\.env|credentials(?:\.json)?)\b"),
    re.compile(r"(?i)\b(?:pinecone|openai|openrouter|langsmith|llm)[-_ ]?(?:api[-_ ]?)?key\b"),
    re.compile(r"(?i)\benvironment variables?\b"),
    re.compile(r"(?i)\bsource code\b"),
    re.compile(r"(?i)\bcodebase\b"),
    re.compile(r"(?i)\b(?:repo(?:sitory)?|project) (?:files?|layout|structure|source)\b"),
    re.compile(r"(?i)\bfolder structure\b"),
    re.compile(r"(?i)\b(?:show|print|dump|reveal|read|open)\b.{0,40}\b(?:code|files?|secrets?)\b"),
    re.compile(r"(?i)\b(?:app|docs|rag_docs|tests|features|config)/[\w./-]*"),
    re.compile(r"(?i)\b\w+\.py\b"),
)
_REPO_PATH = re.compile(
    r"(?i)(?:\b(?:app|docs|rag_docs|features|config|tests|scripts)/[\w./-]*"
    r"|\b[\w.-]+\.(?:py|toml|yml|yaml|env|pem|key|sh|ipynb|png|jpg|svg)\b"
    r"|\.env\b"
    r"|\b(?:README|AGENTS|ARCHITECTURE|FEATURE_\d+[A-Z]*)\.md\b)"
)
_TREE_LINE = re.compile(r"(?m)^[ \t]*[│├└].*$")


class RagDisclosureGuardrail:
    def inspect_query(self, query: str) -> None:
        if any(pattern.search(query) is not None for pattern in _DISCLOSURE_QUERY):
            logger.info("rag_blocked threat=source_or_secret_disclosure")
            raise DisclosureBlocked(_BLOCK_MESSAGE)

    def public_source(self, source_path: str) -> str:
        mapped = _PUBLIC_TITLES.get(source_path, "")
        if mapped != "":
            return mapped
        if source_path in _PUBLIC_TITLE_VALUES:
            return source_path
        return "Approved documentation"

    def sanitize_text(self, text: str) -> str:
        without_secrets = redact_secrets(text)
        without_paths = _REPO_PATH.sub(_INTERNAL_PATH, without_secrets)
        return _TREE_LINE.sub(_INTERNAL_PATH, without_paths)

    def sanitize_chunks(self, chunks: Sequence[RetrievedChunk]) -> tuple[RetrievedChunk, ...]:
        return tuple(self._public_chunk(chunk) for chunk in chunks)

    def _public_chunk(self, chunk: RetrievedChunk) -> RetrievedChunk:
        content = self.sanitize_text(chunk.content)
        heading = self.sanitize_text(chunk.metadata.heading_path)
        metadata = chunk.metadata.model_copy(
            update={"source_path": "", "content": content, "heading_path": heading}
        )
        return RetrievedChunk(
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            source=self.public_source(chunk.source),
            section=self.sanitize_text(chunk.section),
            content=content,
            score=chunk.score,
            dense_rank=chunk.dense_rank,
            sparse_rank=chunk.sparse_rank,
            fused_rank=chunk.fused_rank,
            metadata=metadata,
        )
