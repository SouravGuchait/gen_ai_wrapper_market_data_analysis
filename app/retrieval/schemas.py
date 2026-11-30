from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, ConfigDict


class ChunkMetadata(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    document_id: str = ""
    chunk_id: str = ""
    document_name: str = ""
    source_type: str = ""
    source_path: str = ""
    section: str = ""
    heading_path: str = ""
    document_version: str = ""
    content_hash: str = ""
    access_scope: str = "approved"
    updated_at: str = ""
    content: str = ""
    document_type: str = ""


@dataclass(frozen=True)
class SparseVector:
    indices: tuple[int, ...]
    values: tuple[float, ...]


@dataclass(frozen=True)
class LoadedDocument:
    document_id: str
    document_name: str
    document_type: str
    source_path: str
    source_type: str
    text: str
    content_hash: str
    updated_at: str
    access_scope: str


@dataclass(frozen=True)
class PreparedChunk:
    document_id: str
    chunk_id: str
    text: str
    metadata: ChunkMetadata


@dataclass(frozen=True)
class EmbeddedChunk:
    chunk: PreparedChunk
    dense: tuple[float, ...]
    sparse: SparseVector


@dataclass(frozen=True)
class ScoredChunk:
    chunk_id: str
    score: float
    metadata: ChunkMetadata


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: str
    chunk_id: str
    source: str
    section: str
    content: str
    score: float
    dense_rank: int
    sparse_rank: int
    fused_rank: int
    metadata: ChunkMetadata


@dataclass(frozen=True)
class RetrievalRequest:
    query: str
    access_scope: str
    request_id: str = ""
    user_id: str = ""
    document_type: str = ""
    document_id: str = ""
    source_path: str = ""


@dataclass(frozen=True)
class StoredDocumentState:
    content_hash: str = ""
    access_scope: str = ""


@dataclass(frozen=True)
class IngestionReport:
    document_id: str
    source_path: str
    status: str
    chunk_count: int = 0
    detail: str = ""


@dataclass(frozen=True)
class RagAnswer:
    text: str
    sources: tuple[str, ...]
    chunks: tuple[RetrievedChunk, ...]
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int
    overlap: int


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str
    model_id: str
    sparse_model_id: str
    dimensions: int
    batch_size: int
    timeout_seconds: float


@dataclass(frozen=True)
class FusionConfig:
    dense_top_k: int
    sparse_top_k: int
    final_top_k: int
    rrf_k: int
    dense_weight: float
    sparse_weight: float
    minimum_score: float


@dataclass(frozen=True)
class StoreQuery:
    top_k: int
    namespace: str
    access_scope: str
    document_type: str = ""
    document_id: str = ""
    source_path: str = ""


class EvaluationCase(BaseModel):
    question: str
    expected_document_id: str = ""
    expected_source: str = ""
