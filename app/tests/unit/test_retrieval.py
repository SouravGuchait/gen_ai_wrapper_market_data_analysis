import asyncio

import pytest

from app.retrieval.exceptions import IndexDimensionMismatch, PineconeUnavailable
from app.retrieval.retrieval import HybridRetriever
from app.retrieval.schemas import (
    ChunkMetadata,
    EmbeddedChunk,
    FusionConfig,
    PreparedChunk,
    RetrievalRequest,
)
from app.tests.fakes.rag import FakeEmbedder, FakeStore


def _fusion() -> FusionConfig:
    return FusionConfig(
        dense_top_k=5,
        sparse_top_k=5,
        final_top_k=3,
        rrf_k=60,
        dense_weight=1.0,
        sparse_weight=1.0,
        minimum_score=0.0,
    )


def _chunk(document_id: str, chunk_id: str, text: str, scope: str, source: str) -> EmbeddedChunk:
    metadata = ChunkMetadata(
        document_id=document_id,
        chunk_id=chunk_id,
        source_path=source,
        section=document_id,
        content=text,
        access_scope=scope,
        document_type=document_id,
    )
    prepared = PreparedChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        text=text,
        metadata=metadata,
    )
    embedder = FakeEmbedder()
    dense = asyncio.run(embedder.embed_dense([text], "passage"))[0]
    sparse = asyncio.run(embedder.embed_sparse([text], "passage"))[0]
    return EmbeddedChunk(chunk=prepared, dense=tuple(dense), sparse=sparse)


def test_hybrid_retrieval_returns_sources_and_ranks() -> None:
    store = FakeStore()
    architecture = _chunk(
        "architecture",
        "architecture#0001",
        "FastAPI owns retrieval orchestration and prompts.",
        "staff",
        "rag_docs/ARCHITECTURE.md",
    )
    django = _chunk(
        "django-context",
        "django-context#0001",
        "Django exposes GET /api/v1/auth/me/ for FastAPI.",
        "staff",
        "rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md",
    )
    asyncio.run(store.upsert_chunks([architecture, django]))
    retriever = HybridRetriever(FakeEmbedder(), store, _fusion(), "approved-docs")

    hits = asyncio.run(
        retriever.retrieve(
            RetrievalRequest(
                query="What does FastAPI own in the architecture?",
                access_scope="staff",
                request_id="req-1",
                user_id="21",
            )
        )
    )

    assert hits[0].source in {
        "rag_docs/ARCHITECTURE.md",
        "rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md",
    }
    assert hits[0].fused_rank == 1
    assert hits[0].chunk_id != ""
    assert "password" not in hits[0].content.lower()


def test_metadata_and_access_scope_filters_hide_private_chunks() -> None:
    store = FakeStore()
    public = _chunk(
        "analytics-business-logic",
        "analytics-business-logic#0001",
        "simple return is a fraction",
        "approved",
        "rag_docs/ANALYTICS_BUSINESS_LOGIC.md",
    )
    staff = _chunk(
        "architecture",
        "architecture#0001",
        "FastAPI owns retrieval orchestration",
        "staff",
        "rag_docs/ARCHITECTURE.md",
    )
    private = _chunk("secret", "secret#0001", "private runbook", "private", "private/runbook.md")
    asyncio.run(store.upsert_chunks([public, staff, private]))
    retriever = HybridRetriever(FakeEmbedder(), store, _fusion(), "approved-docs")

    public_hits = asyncio.run(
        retriever.retrieve(
            RetrievalRequest(
                query="simple return FastAPI private runbook",
                access_scope="approved",
                request_id="req-2",
                user_id="21",
            )
        )
    )
    staff_hits = asyncio.run(
        retriever.retrieve(
            RetrievalRequest(
                query="FastAPI owns retrieval",
                access_scope="staff",
                request_id="req-3",
                user_id="7",
            )
        )
    )

    assert all(hit.metadata.access_scope == "approved" for hit in public_hits)
    assert all(hit.source != "private/runbook.md" for hit in public_hits)
    assert all(hit.source != "rag_docs/ARCHITECTURE.md" for hit in public_hits)
    assert any(hit.source == "rag_docs/ARCHITECTURE.md" for hit in staff_hits)
    assert all(hit.source != "private/runbook.md" for hit in staff_hits)


def test_empty_index_returns_no_chunks() -> None:
    retriever = HybridRetriever(FakeEmbedder(), FakeStore(), _fusion(), "approved-docs")
    hits = asyncio.run(
        retriever.retrieve(RetrievalRequest(query="missing", access_scope="approved"))
    )
    assert hits == []


def test_dimension_mismatch_and_pinecone_failures_surface() -> None:
    retriever = HybridRetriever(
        FakeEmbedder(),
        FakeStore(fail="dimension"),
        _fusion(),
        "approved-docs",
    )
    with pytest.raises(IndexDimensionMismatch):
        asyncio.run(retriever.retrieve(RetrievalRequest(query="ecs", access_scope="approved")))

    unavailable = HybridRetriever(
        FakeEmbedder(),
        FakeStore(fail="unavailable"),
        _fusion(),
        "approved-docs",
    )
    with pytest.raises(PineconeUnavailable):
        asyncio.run(unavailable.retrieve(RetrievalRequest(query="ecs", access_scope="approved")))
