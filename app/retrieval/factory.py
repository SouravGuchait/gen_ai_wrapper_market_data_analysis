from dataclasses import dataclass
from typing import Protocol

from pinecone import PineconeAsyncio

from app.core.config import Settings
from app.retrieval.chunking import MarkdownChunker
from app.retrieval.document_loader import ApprovedDocumentLoader, parse_approved_sources, repo_root
from app.retrieval.embeddings import InferencePort, PineconeEmbeddingClient
from app.retrieval.exceptions import RetrievalNotConfigured, UnsupportedEmbeddingProvider
from app.retrieval.ingestion import IngestionPipeline
from app.retrieval.retrieval import HybridRetriever
from app.retrieval.schemas import ChunkingConfig, EmbeddingConfig, FusionConfig
from app.retrieval.service import ChunkRetriever
from app.retrieval.vector_store import PineconeIndexAdapter, PineconeVectorStore, _async_op


class AsyncCloser(Protocol):
    async def close(self) -> None: ...


@dataclass
class RetrievalResources:
    retriever: ChunkRetriever
    pipeline: IngestionPipeline
    closers: tuple[AsyncCloser, ...]

    async def aclose(self) -> None:
        for closer in self.closers:
            await closer.close()


class InferenceAdapter:
    def __init__(self, inference: object) -> None:
        self._inference = inference

    async def embed(
        self,
        model: str,
        inputs: list[str],
        parameters: dict[str, str | int],
    ) -> object:
        return await _async_op(self._inference, "embed")(
            model=model,
            inputs=inputs,
            parameters=parameters,
        )


def create_retrieval_resources(settings: Settings) -> RetrievalResources:
    key, host = _require_pinecone(settings)
    embed_config = _embedding_config(settings)
    client = PineconeAsyncio(api_key=key)
    index = client.IndexAsyncio(host=host)
    adapter = PineconeIndexAdapter(index)
    inference: InferencePort = InferenceAdapter(client.inference)
    embedder = PineconeEmbeddingClient(inference, embed_config)
    store = PineconeVectorStore(adapter, settings.pinecone_namespace, embed_config.dimensions)
    loader = ApprovedDocumentLoader(
        repo_root(),
        parse_approved_sources(settings.rag_approved_sources),
    )
    chunker = MarkdownChunker(
        ChunkingConfig(chunk_size=settings.rag_chunk_size, overlap=settings.rag_chunk_overlap)
    )
    pipeline = IngestionPipeline(loader, chunker, embedder, store)
    fusion = FusionConfig(
        dense_top_k=settings.rag_dense_top_k,
        sparse_top_k=settings.rag_sparse_top_k,
        final_top_k=settings.rag_final_top_k,
        rrf_k=settings.rag_rrf_k,
        dense_weight=settings.rag_dense_weight,
        sparse_weight=settings.rag_sparse_weight,
        minimum_score=settings.rag_minimum_score,
    )
    retriever = HybridRetriever(embedder, store, fusion, settings.pinecone_namespace)
    return RetrievalResources(retriever=retriever, pipeline=pipeline, closers=(adapter, client))


def _require_pinecone(settings: Settings) -> tuple[str, str]:
    key = settings.pinecone_api_key.get_secret_value().strip()
    host = settings.pinecone_host.strip()
    name = settings.pinecone_index_name.strip()
    if key == "" or host == "" or name == "":
        raise RetrievalNotConfigured("Pinecone is not configured")
    return key, host


def _embedding_config(settings: Settings) -> EmbeddingConfig:
    provider = settings.embedding_provider.strip().lower()
    if provider == "":
        raise RetrievalNotConfigured("Embedding provider is not configured")
    if provider != "pinecone":
        raise UnsupportedEmbeddingProvider("Embedding provider is not supported")
    model = settings.embedding_model_id.strip()
    sparse = settings.sparse_embedding_model_id.strip()
    if model == "" or sparse == "" or settings.embedding_dimensions <= 0:
        raise RetrievalNotConfigured("Embedding provider is not configured")
    return EmbeddingConfig(
        provider=provider,
        model_id=model,
        sparse_model_id=sparse,
        dimensions=settings.embedding_dimensions,
        batch_size=settings.embedding_batch_size,
        timeout_seconds=settings.embedding_timeout_seconds,
    )
