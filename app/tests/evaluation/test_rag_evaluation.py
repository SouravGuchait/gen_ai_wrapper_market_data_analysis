import asyncio

from app.retrieval.evaluation import EVALUATION_CASES
from app.retrieval.retrieval import HybridRetriever
from app.retrieval.schemas import (
    ChunkMetadata,
    EmbeddedChunk,
    FusionConfig,
    PreparedChunk,
    RetrievalRequest,
)
from app.tests.fakes.rag import FakeEmbedder, FakeStore


def _chunk(document_id: str, source: str, text: str, scope: str = "staff") -> EmbeddedChunk:
    metadata = ChunkMetadata(
        document_id=document_id,
        chunk_id=f"{document_id}#0001",
        source_path=source,
        section=document_id,
        content=text,
        access_scope=scope,
        document_type=document_id,
    )
    prepared = PreparedChunk(
        document_id=document_id,
        chunk_id=metadata.chunk_id,
        text=text,
        metadata=metadata,
    )
    embedder = FakeEmbedder()
    dense = asyncio.run(embedder.embed_dense([text], "passage"))[0]
    sparse = asyncio.run(embedder.embed_sparse([text], "passage"))[0]
    return EmbeddedChunk(chunk=prepared, dense=tuple(dense), sparse=sparse)


def test_evaluation_questions_retrieve_expected_sources() -> None:
    store = FakeStore()
    asyncio.run(
        store.upsert_chunks(
            [
                _chunk(
                    "architecture",
                    "rag_docs/ARCHITECTURE.md",
                    "FastAPI owns retrieval. Django owns authentication and analytics.",
                ),
                _chunk(
                    "genai-api-fargate-context",
                    "rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md",
                    "Validation rules are approved or rejected by the owner. "
                    "Django communicates with FastAPI over HTTP. Redis is used as cache. "
                    "The application deploys to ECS Fargate. Draft versions differ from approved rules. "
                    "Dataset validation uses the rules API.",
                ),
                _chunk(
                    "retrieval-and-cache",
                    "rag_docs/RETRIEVAL_AND_CACHE.md",
                    "Hybrid retrieval combines dense embeddings with sparse lexical vectors. "
                    "Fuse ranked lists with Reciprocal Rank Fusion. "
                    "Redis cache keys include access scope and query parameters.",
                ),
                _chunk(
                    "market-data-context",
                    "rag_docs/MARKET_DATA_CONTEXT.md",
                    "Authentication routes include GET /api/v1/auth/me/ for the current user's profile. "
                    "Users log in with username or email and receive JWT access tokens.",
                ),
                _chunk(
                    "validation-rule-guide",
                    "rag_docs/VALIDATION_RULE_GUIDE.md",
                    "A pending version can be approved or rejected by you as the owner. "
                    "An approved version cannot be edited. A draft can be revised.",
                    "approved",
                ),
                _chunk(
                    "analytics-business-logic",
                    "rag_docs/ANALYTICS_BUSINESS_LOGIC.md",
                    "Daily returns use imported daily bars. Trade candles are not used for returns.",
                    "approved",
                ),
                _chunk(
                    "user-analytics-guidance",
                    "rag_docs/USER_ANALYTICS_GUIDANCE.md",
                    "If analytics is requested but the file is still in the ingestion queue, "
                    "say it is still processing and do not invent numbers.",
                    "approved",
                ),
            ]
        )
    )
    retriever = HybridRetriever(
        FakeEmbedder(),
        store,
        FusionConfig(5, 5, 3, 60, 1.0, 1.0, 0.0),
        "approved-docs",
    )

    matched = 0
    for case in EVALUATION_CASES:
        hits = asyncio.run(
            retriever.retrieve(RetrievalRequest(query=case.question, access_scope="staff"))
        )
        sources = [hit.source for hit in hits]
        if case.expected_source in sources:
            matched += 1

    assert matched >= 4
    assert len(EVALUATION_CASES) >= 6
