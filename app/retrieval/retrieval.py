import logging

from langsmith import traceable

from app.retrieval.embeddings import QUERY_INPUT, EmbeddingClient
from app.retrieval.exceptions import EmbeddingError
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.schemas import (
    FusionConfig,
    RetrievalRequest,
    RetrievedChunk,
    SparseVector,
    StoreQuery,
)
from app.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(
        self,
        embedder: EmbeddingClient,
        store: VectorStore,
        fusion: FusionConfig,
        namespace: str,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._fusion = fusion
        self._namespace = namespace

    @traceable(name="rag_hybrid_retrieve", run_type="retriever")
    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        await self._store.assert_dimension()
        dense, sparse = await self._embed_query(request.query)
        dense_hits = await self._store.query_dense(
            dense,
            _store_query(request, self._namespace, self._fusion.dense_top_k),
        )
        sparse_hits = await self._store.query_sparse(
            sparse,
            _store_query(request, self._namespace, self._fusion.sparse_top_k),
        )
        fused = reciprocal_rank_fusion(dense_hits, sparse_hits, self._fusion)
        logger.info(
            "rag_retrieve request_id=%s user_id=%s dense=%d sparse=%d fused=%d",
            request.request_id,
            request.user_id,
            len(dense_hits),
            len(sparse_hits),
            len(fused),
        )
        return fused

    async def _embed_query(self, query: str) -> tuple[list[float], SparseVector]:
        dense = await self._embedder.embed_dense([query], QUERY_INPUT)
        sparse = await self._embedder.embed_sparse([query], QUERY_INPUT)
        if len(dense) != 1 or len(sparse) != 1:
            raise EmbeddingError("Embedding provider returned an invalid response")
        return dense[0], sparse[0]


def _store_query(request: RetrievalRequest, namespace: str, top_k: int) -> StoreQuery:
    return StoreQuery(
        top_k=top_k,
        namespace=namespace,
        access_scope=request.access_scope,
        document_type=request.document_type,
        document_id=request.document_id,
        source_path=request.source_path,
    )
