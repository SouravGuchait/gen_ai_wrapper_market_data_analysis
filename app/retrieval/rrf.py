from collections.abc import Sequence

from app.retrieval.schemas import FusionConfig, RetrievedChunk, ScoredChunk


def reciprocal_rank_fusion(
    dense: Sequence[ScoredChunk],
    sparse: Sequence[ScoredChunk],
    config: FusionConfig,
) -> list[RetrievedChunk]:
    dense_ranks = {hit.chunk_id: index for index, hit in enumerate(dense, start=1)}
    sparse_ranks = {hit.chunk_id: index for index, hit in enumerate(sparse, start=1)}
    by_id = {hit.chunk_id: hit for hit in sparse}
    by_id.update({hit.chunk_id: hit for hit in dense})
    fused: list[tuple[float, ScoredChunk, int, int]] = []
    for chunk_id, hit in by_id.items():
        dense_rank = dense_ranks.get(chunk_id, 0)
        sparse_rank = sparse_ranks.get(chunk_id, 0)
        score = _rrf_score(dense_rank, sparse_rank, config)
        if score >= config.minimum_score:
            fused.append((score, hit, dense_rank, sparse_rank))
    fused.sort(key=lambda item: item[0], reverse=True)
    selected = fused[: config.final_top_k]
    return [_retrieved(item, fused_rank) for fused_rank, item in enumerate(selected, start=1)]


def _rrf_score(dense_rank: int, sparse_rank: int, config: FusionConfig) -> float:
    score = 0.0
    if dense_rank > 0:
        score += config.dense_weight / (config.rrf_k + dense_rank)
    if sparse_rank > 0:
        score += config.sparse_weight / (config.rrf_k + sparse_rank)
    return score


def _retrieved(
    item: tuple[float, ScoredChunk, int, int],
    fused_rank: int,
) -> RetrievedChunk:
    score, hit, dense_rank, sparse_rank = item
    metadata = hit.metadata
    return RetrievedChunk(
        document_id=metadata.document_id,
        chunk_id=hit.chunk_id,
        source=metadata.source_path,
        section=metadata.section,
        content=metadata.content,
        score=score,
        dense_rank=dense_rank,
        sparse_rank=sparse_rank,
        fused_rank=fused_rank,
        metadata=metadata,
    )
