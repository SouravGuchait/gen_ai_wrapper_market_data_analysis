import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.clients.django import DjangoClient
from app.core.config import Settings
from app.llm.factory import provider_config
from app.llm.providers.openai_compatible import OpenAICompatibleProvider
from app.llm.rate_limit import RateLimiter
from app.main import app
from app.retrieval.chunking import MarkdownChunker
from app.retrieval.document_loader import ApprovedDocumentLoader
from app.retrieval.factory import RetrievalResources
from app.retrieval.ingestion import IngestionPipeline
from app.retrieval.retrieval import HybridRetriever
from app.retrieval.schemas import (
    ChunkingConfig,
    ChunkMetadata,
    EmbeddedChunk,
    FusionConfig,
    PreparedChunk,
)
from app.tests.fakes.rag import FakeEmbedder, FakeStore

_PROMPT = "What is a simple return?"
_STAFF_PROMPT = "What does FastAPI own?"


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "llm_provider": "xai",
            "llm_model_id": "configured-model",
            "llm_api_key": "sk-test-secret",
            "llm_base_url": "https://example.invalid/v1",
            "llm_max_output_tokens": 64,
            "llm_timeout_seconds": 5.0,
            "llm_max_retries": 0,
        }
    )


def _clear_state() -> None:
    for name in ("django_client", "llm_provider", "llm_rate_limiter", "retrieval_resources"):
        if hasattr(app.state, name):
            delattr(app.state, name)


def _embedded(
    embedder: FakeEmbedder,
    *,
    document_id: str,
    source_path: str,
    content: str,
    access_scope: str,
    section: str,
) -> EmbeddedChunk:
    metadata = ChunkMetadata(
        document_id=document_id,
        chunk_id=f"{document_id}#0001",
        source_path=source_path,
        section=section,
        content=content,
        access_scope=access_scope,
        document_type=document_id,
    )
    chunk = PreparedChunk(
        document_id=document_id,
        chunk_id=metadata.chunk_id,
        text=content,
        metadata=metadata,
    )
    dense = asyncio.run(embedder.embed_dense([content], "passage"))[0]
    sparse = asyncio.run(embedder.embed_sparse([content], "passage"))[0]
    return EmbeddedChunk(chunk=chunk, dense=tuple(dense), sparse=sparse)


def _stack() -> RetrievalResources:
    store = FakeStore()
    embedder = FakeEmbedder()
    asyncio.run(
        store.upsert_chunks(
            [
                _embedded(
                    embedder,
                    document_id="analytics-business-logic",
                    source_path="rag_docs/ANALYTICS_BUSINESS_LOGIC.md",
                    content="Simple return is the fractional change from the previous close.",
                    access_scope="approved",
                    section="Daily returns",
                ),
                _embedded(
                    embedder,
                    document_id="architecture",
                    source_path="rag_docs/ARCHITECTURE.md",
                    content="FastAPI owns retrieval orchestration.",
                    access_scope="staff",
                    section="FastAPI owns",
                ),
            ]
        )
    )
    retriever = HybridRetriever(
        embedder,
        store,
        FusionConfig(5, 5, 3, 60, 1.0, 1.0, 0.0),
        "approved-docs",
    )
    pipeline = IngestionPipeline(
        ApprovedDocumentLoader(Path("."), ("README.md",)),
        MarkdownChunker(ChunkingConfig(400, 20)),
        embedder,
        store,
    )
    return RetrievalResources(retriever=retriever, pipeline=pipeline, closers=())


def _prepare(*, staff: bool = False, superuser: bool = False) -> AsyncMock:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": True,
                "message": "Current user profile",
                "data": {
                    "id": 21,
                    "username": "alice",
                    "email": "alice@example.com",
                    "is_staff": staff,
                    "is_superuser": superuser,
                },
                "errors": None,
            },
        )

    app.state.django_client = DjangoClient(
        "http://django.test/",
        transport=httpx.MockTransport(handler),
    )
    app.state.llm_rate_limiter = RateLimiter(10, 60)
    app.state.retrieval_resources = _stack()
    model = ChatOpenAI(
        model="configured-model",
        api_key=SecretStr("unused"),
        base_url="https://example.invalid/v1",
        max_retries=0,
        timeout=5,
    )

    async def sleeper(_delay: float) -> None:
        return None

    app.state.llm_provider = OpenAICompatibleProvider(provider_config(_settings()), model, sleeper)
    return AsyncMock(
        return_value=AIMessage(
            content="Simple return is a fraction.",
            id="provider-request-1",
            response_metadata={"finish_reason": "stop"},
            usage_metadata={"input_tokens": 4, "output_tokens": 6, "total_tokens": 10},
        )
    )


def test_retrieval_resources_are_created_on_the_event_loop() -> None:
    _clear_state()
    seen = {"loop": False}
    resources = _stack()

    def fake_create(_settings: Settings) -> RetrievalResources:
        asyncio.get_running_loop()
        seen["loop"] = True
        return resources

    try:
        _prepare()
        delattr(app.state, "retrieval_resources")
        with (
            patch("app.api.dependencies.create_retrieval_resources", fake_create),
            TestClient(app) as client,
        ):
            response = client.post(
                "/api/v1/rag/retrieve/",
                json={"message": _PROMPT},
                headers={"Authorization": "Bearer test-access-token"},
            )
    finally:
        _clear_state()

    assert response.status_code == 200
    assert seen["loop"] is True


def test_retrieve_requires_auth_and_ignores_client_access_scope() -> None:
    _clear_state()
    try:
        _prepare()
        with TestClient(app) as client:
            denied = client.post("/api/v1/rag/retrieve/", json={"message": _PROMPT})
            forbidden_scope = client.post(
                "/api/v1/rag/retrieve/",
                json={"message": _PROMPT, "access_scope": "private"},
                headers={"Authorization": "Bearer test-access-token"},
            )
            ok = client.post(
                "/api/v1/rag/retrieve/",
                json={"message": _PROMPT},
                headers={"Authorization": "Bearer test-access-token"},
            )
    finally:
        _clear_state()

    assert denied.status_code == 401
    assert forbidden_scope.status_code == 422
    assert ok.status_code == 200
    body = ok.json()
    assert body["success"] is True
    assert "Analytics guide" in body["data"]["sources"]
    assert "Architecture" not in body["data"]["sources"]
    assert "rag_docs/ARCHITECTURE.md" not in str(body)
    assert body["data"]["chunks"][0]["access_scope"] == "approved"


def test_staff_retrieve_includes_internal_docs() -> None:
    _clear_state()
    try:
        _prepare(staff=True)
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/rag/retrieve/",
                json={"message": _STAFF_PROMPT},
                headers={"Authorization": "Bearer test-access-token"},
            )
    finally:
        _clear_state()

    assert response.status_code == 200
    sources = response.json()["data"]["sources"]
    assert "Architecture" in sources
    assert "rag_docs/ARCHITECTURE.md" not in str(response.json())


def test_query_returns_grounded_answer_without_secrets() -> None:
    _clear_state()
    try:
        mock = _prepare()
        with (
            patch.object(ChatOpenAI, "ainvoke", mock),
            TestClient(app) as client,
        ):
            response = client.post(
                "/api/v1/rag/query/",
                json={"message": _PROMPT},
                headers={"Authorization": "Bearer test-access-token"},
            )
    finally:
        _clear_state()

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["response"] == "Simple return is a fraction."
    assert body["data"]["provider"] == "xai"
    assert "sk-test-secret" not in str(body)
    assert "rag_docs/ARCHITECTURE.md" not in str(body)


def test_evaluate_is_admin_only() -> None:
    _clear_state()
    try:
        _prepare(staff=False)
        with TestClient(app) as client:
            denied = client.post(
                "/api/v1/rag/evaluate/",
                headers={"Authorization": "Bearer test-access-token"},
            )
        _clear_state()
        _prepare(staff=True)
        with TestClient(app) as client:
            allowed = client.post(
                "/api/v1/rag/evaluate/",
                headers={"Authorization": "Bearer test-access-token"},
            )
        _clear_state()
        _prepare(staff=False, superuser=True)
        with TestClient(app) as client:
            superuser = client.post(
                "/api/v1/rag/evaluate/",
                headers={"Authorization": "Bearer test-access-token"},
            )
    finally:
        _clear_state()

    assert denied.status_code == 403
    assert allowed.status_code == 200
    assert superuser.status_code == 200
    assert allowed.json()["success"] is True
    assert len(allowed.json()["data"]["results"]) >= 1
    payload = str(allowed.json())
    assert "docs/" not in payload
    assert ".py" not in payload
    assert "xai-" not in payload
