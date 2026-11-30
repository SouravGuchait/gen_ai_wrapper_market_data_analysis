import asyncio
from pathlib import Path

import pytest

from app.retrieval.chunking import MarkdownChunker
from app.retrieval.document_loader import ApprovedDocumentLoader
from app.retrieval.exceptions import PineconeUnavailable
from app.retrieval.ingestion import IngestionPipeline
from app.retrieval.schemas import (
    ChunkingConfig,
    ChunkMetadata,
    EmbeddedChunk,
    PreparedChunk,
    SparseVector,
    StoreQuery,
)
from app.retrieval.vector_store import IndexQuery, PineconeVectorStore, VectorRecord
from app.tests.fakes.rag import FakeEmbedder, FakeStore


class _MissingNamespace(Exception):
    status = 400


class _DocumentSchemaError(Exception):
    status = 400
    body = (
        '{"code":3,"message":"This index has a document schema, '
        'so writes must go through the documents API."}'
    )


class _DenseOnlySparseError(Exception):
    status = 400
    body = (
        '{"code":3,"message":"Cannot query index with dense '
        "'vector_type' with only sparse vector\"}"
    )


class _FailingIndex:
    def __init__(self, error: Exception) -> None:
        self._error = error

    async def upsert(
        self, vectors: list[VectorRecord], namespace: str, show_progress: bool
    ) -> object:
        del vectors, namespace, show_progress
        raise self._error

    async def query_vectors(self, request: IndexQuery) -> object:
        del request
        raise self._error

    async def delete_filtered(
        self, metadata_filter: dict[str, dict[str, str]], namespace: str
    ) -> object:
        del metadata_filter, namespace
        raise self._error

    async def delete_ids(self, ids: list[str], namespace: str) -> object:
        del ids, namespace
        raise self._error

    async def fetch(self, ids: list[str], namespace: str) -> object:
        del ids, namespace
        raise self._error

    async def describe_index_stats(self) -> object:
        raise self._error

    async def list_paginated(self, prefix: str, limit: int, namespace: str) -> object:
        del prefix, limit, namespace
        raise self._error


def _pipeline(tmp_path: Path, store: FakeStore, embedder: FakeEmbedder) -> IngestionPipeline:
    docs = tmp_path / "rag_docs"
    docs.mkdir(exist_ok=True)
    architecture = docs / "ARCHITECTURE.md"
    if not architecture.exists():
        architecture.write_text(
            "# Architecture\n\nFastAPI owns retrieval and prompts.\n",
            encoding="utf-8",
        )
    loader = ApprovedDocumentLoader(tmp_path, ("rag_docs/ARCHITECTURE.md",))
    chunker = MarkdownChunker(ChunkingConfig(chunk_size=400, overlap=20))
    return IngestionPipeline(loader, chunker, embedder, store)


def test_ingest_skips_unchanged_documents(tmp_path: Path) -> None:
    store = FakeStore()
    pipeline = _pipeline(tmp_path, store, FakeEmbedder())

    first = asyncio.run(pipeline.ingest_path("rag_docs/ARCHITECTURE.md"))
    skipped = asyncio.run(pipeline.ingest_path("rag_docs/ARCHITECTURE.md"))

    assert first.status == "ingested"
    assert first.chunk_count >= 1
    assert skipped.status == "unchanged"
    assert skipped.chunk_count == 0


def test_ingest_rewrites_when_access_scope_changes(tmp_path: Path) -> None:
    store = FakeStore()
    pipeline = _pipeline(tmp_path, store, FakeEmbedder())
    asyncio.run(pipeline.ingest_path("rag_docs/ARCHITECTURE.md"))
    for item in store.records.values():
        item.chunk.metadata.access_scope = "approved"

    rewritten = asyncio.run(pipeline.ingest_path("rag_docs/ARCHITECTURE.md"))

    assert rewritten.status == "ingested"
    assert all(item.chunk.metadata.access_scope == "staff" for item in store.records.values())


def test_updated_document_replaces_stale_chunks(tmp_path: Path) -> None:
    store = FakeStore()
    pipeline = _pipeline(tmp_path, store, FakeEmbedder())
    asyncio.run(pipeline.ingest_path("rag_docs/ARCHITECTURE.md"))

    (tmp_path / "rag_docs" / "ARCHITECTURE.md").write_text(
        "# Architecture\n\nUpdated FastAPI ownership notes.\n\n## Extra\n\nMore text.\n",
        encoding="utf-8",
    )
    updated = asyncio.run(pipeline.ingest_path("rag_docs/ARCHITECTURE.md"))

    assert updated.status == "ingested"
    assert all(item.startswith("architecture#") for item in store.records)


def test_failed_embedding_does_not_delete_existing_vectors(tmp_path: Path) -> None:
    store = FakeStore()
    asyncio.run(_pipeline(tmp_path, store, FakeEmbedder()).ingest_path("rag_docs/ARCHITECTURE.md"))
    existing = dict(store.records)

    (tmp_path / "rag_docs" / "ARCHITECTURE.md").write_text(
        "# Architecture\n\nChanged enough to re-embed.\n",
        encoding="utf-8",
    )
    report = asyncio.run(
        _pipeline(tmp_path, store, FakeEmbedder(fail="dense")).ingest_path(
            "rag_docs/ARCHITECTURE.md"
        )
    )

    assert report.status == "failed"
    assert store.records == existing


def test_duplicate_ingest_after_delete_reuses_stable_ids(tmp_path: Path) -> None:
    store = FakeStore()
    pipeline = _pipeline(tmp_path, store, FakeEmbedder())
    asyncio.run(pipeline.ingest_path("rag_docs/ARCHITECTURE.md"))
    ids = list(store.records)
    asyncio.run(pipeline.delete_document("architecture"))
    asyncio.run(pipeline.ingest_path("rag_docs/ARCHITECTURE.md"))

    assert ids == list(store.records)


def test_delete_removes_document_vectors() -> None:
    store = FakeStore()
    metadata = ChunkMetadata(document_id="architecture", chunk_id="architecture#0001")
    chunk = PreparedChunk(
        document_id="architecture",
        chunk_id="architecture#0001",
        text="body",
        metadata=metadata,
    )
    store.records["architecture#0001"] = EmbeddedChunk(
        chunk=chunk,
        dense=(0.1, 0.2),
        sparse=SparseVector(indices=(), values=()),
    )

    report = asyncio.run(
        IngestionPipeline(
            ApprovedDocumentLoader(Path("."), ("README.md",)),
            MarkdownChunker(ChunkingConfig(400, 20)),
            FakeEmbedder(),
            store,
        ).delete_document("architecture")
    )

    assert report.status == "deleted"
    assert store.records == {}


def test_missing_pinecone_namespace_is_treated_as_empty() -> None:
    store = PineconeVectorStore(_FailingIndex(_MissingNamespace()), "approved-docs", 8)
    listed = asyncio.run(store.list_document_ids("architecture"))
    assert listed == []


def test_document_schema_list_is_not_treated_as_empty() -> None:
    store = PineconeVectorStore(_FailingIndex(_DocumentSchemaError()), "approved-docs", 8)
    with pytest.raises(PineconeUnavailable, match="document schema"):
        asyncio.run(store.list_document_ids("architecture"))


def test_document_schema_upsert_surfaces_pinecone_message() -> None:
    store = PineconeVectorStore(_FailingIndex(_DocumentSchemaError()), "approved-docs", 8)
    metadata = ChunkMetadata(document_id="architecture", chunk_id="architecture#0001")
    chunk = PreparedChunk(
        document_id="architecture",
        chunk_id="architecture#0001",
        text="body",
        metadata=metadata,
    )
    embedded = EmbeddedChunk(
        chunk=chunk,
        dense=(0.1, 0.2),
        sparse=SparseVector(indices=(1,), values=(0.5,)),
    )
    with pytest.raises(PineconeUnavailable, match="document schema"):
        asyncio.run(store.upsert_chunks([embedded]))


def test_sparse_query_on_dense_index_returns_no_hits() -> None:
    store = PineconeVectorStore(_FailingIndex(_DenseOnlySparseError()), "approved-docs", 8)
    hits = asyncio.run(
        store.query_sparse(
            SparseVector(indices=(1,), values=(0.5,)),
            StoreQuery(top_k=5, namespace="approved-docs", access_scope="approved"),
        )
    )
    assert hits == []
