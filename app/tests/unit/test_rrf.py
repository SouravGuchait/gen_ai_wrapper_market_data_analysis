from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.schemas import ChunkMetadata, FusionConfig, ScoredChunk


def _hit(chunk_id: str, source: str, score: float) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk_id,
        score=score,
        metadata=ChunkMetadata(
            document_id="architecture",
            chunk_id=chunk_id,
            source_path=source,
            content=f"body-{chunk_id}",
            access_scope="approved",
        ),
    )


def test_rrf_prefers_items_present_in_both_lists() -> None:
    dense = [_hit("a", "docs/ARCHITECTURE.md", 0.9), _hit("b", "README.md", 0.8)]
    sparse = [_hit("b", "README.md", 0.7), _hit("c", "docs/ANALYTICS_BUSINESS_LOGIC.md", 0.6)]
    config = FusionConfig(
        dense_top_k=5,
        sparse_top_k=5,
        final_top_k=3,
        rrf_k=60,
        dense_weight=1.0,
        sparse_weight=1.0,
        minimum_score=0.0,
    )

    fused = reciprocal_rank_fusion(dense, sparse, config)

    assert [item.chunk_id for item in fused][0] == "b"
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
    assert fused[0].fused_rank == 1
    assert fused[0].source == "README.md"


def test_rrf_minimum_score_can_drop_weak_hits() -> None:
    dense = [_hit("only-dense", "docs/ARCHITECTURE.md", 0.1)]
    sparse: list[ScoredChunk] = []
    config = FusionConfig(
        dense_top_k=5,
        sparse_top_k=5,
        final_top_k=3,
        rrf_k=60,
        dense_weight=1.0,
        sparse_weight=1.0,
        minimum_score=0.5,
    )

    fused = reciprocal_rank_fusion(dense, sparse, config)

    assert fused == []
