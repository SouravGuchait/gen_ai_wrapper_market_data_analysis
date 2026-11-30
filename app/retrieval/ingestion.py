import logging
from collections.abc import Sequence
from typing import Protocol

from app.retrieval.document_loader import ApprovedDocumentLoader
from app.retrieval.embeddings import PASSAGE_INPUT, EmbeddingClient
from app.retrieval.exceptions import EmbeddingError, RetrievalError
from app.retrieval.schemas import (
    EmbeddedChunk,
    IngestionReport,
    LoadedDocument,
    PreparedChunk,
    SparseVector,
)
from app.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class DocumentChunker(Protocol):
    def split(self, document: LoadedDocument) -> list[PreparedChunk]: ...


class IngestionPipeline:
    def __init__(
        self,
        loader: ApprovedDocumentLoader,
        chunker: DocumentChunker,
        embedder: EmbeddingClient,
        store: VectorStore,
    ) -> None:
        self._loader = loader
        self._chunker = chunker
        self._embedder = embedder
        self._store = store

    async def ingest_approved(self) -> list[IngestionReport]:
        reports: list[IngestionReport] = []
        for relative in self._loader.sources:
            reports.append(await self.ingest_path(relative))
        return reports

    async def ingest_path(self, relative_path: str) -> IngestionReport:
        try:
            document = self._loader.load(relative_path)
            return await self._ingest_document(document)
        except RetrievalError as exc:
            logger.warning(
                "rag_ingest_failed source=%s error=%s detail=%s",
                relative_path,
                type(exc).__name__,
                str(exc),
            )
            return IngestionReport(
                document_id="",
                source_path=relative_path,
                status="failed",
                detail=str(exc),
            )

    async def delete_document(self, document_id: str) -> IngestionReport:
        await self._store.delete_document(document_id)
        logger.info("rag_deleted document_id=%s", document_id)
        return IngestionReport(
            document_id=document_id,
            source_path="",
            status="deleted",
        )

    async def _ingest_document(self, document: LoadedDocument) -> IngestionReport:
        await self._store.assert_dimension()
        existing = await self._store.stored_document_state(document.document_id)
        if (
            existing.content_hash == document.content_hash
            and existing.access_scope == document.access_scope
        ):
            logger.info("rag_ingest_skipped document_id=%s", document.document_id)
            return IngestionReport(
                document_id=document.document_id,
                source_path=document.source_path,
                status="unchanged",
            )
        chunks = self._chunker.split(document)
        embedded = await _embed_chunks(self._embedder, chunks)
        await self._store.upsert_chunks(embedded)
        await _drop_stale_ids(self._store, document.document_id, embedded)
        logger.info(
            "rag_ingest_succeeded document_id=%s chunks=%d",
            document.document_id,
            len(embedded),
        )
        return IngestionReport(
            document_id=document.document_id,
            source_path=document.source_path,
            status="ingested",
            chunk_count=len(embedded),
        )


async def _embed_chunks(
    embedder: EmbeddingClient,
    chunks: Sequence[PreparedChunk],
) -> list[EmbeddedChunk]:
    texts = [chunk.text for chunk in chunks]
    if len(texts) == 0:
        return []
    dense = await embedder.embed_dense(texts, PASSAGE_INPUT)
    sparse = await embedder.embed_sparse(texts, PASSAGE_INPUT)
    if len(dense) != len(chunks) or len(sparse) != len(chunks):
        raise EmbeddingError("Embedding provider returned an invalid response")
    embedded: list[EmbeddedChunk] = []
    for index, chunk in enumerate(chunks):
        sparse_vector: SparseVector = sparse[index]
        embedded.append(EmbeddedChunk(chunk=chunk, dense=tuple(dense[index]), sparse=sparse_vector))
    return embedded


async def _drop_stale_ids(
    store: VectorStore,
    document_id: str,
    embedded: Sequence[EmbeddedChunk],
) -> None:
    current = {item.chunk.chunk_id for item in embedded}
    existing = await store.list_document_ids(document_id)
    stale = [item for item in existing if item not in current]
    await store.delete_ids(stale)
