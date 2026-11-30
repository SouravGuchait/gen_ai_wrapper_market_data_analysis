# Retrieval, Hybrid Search, Redis
Pinecone hybrid retrieval: dense embeddings for semantic similarity + sparse lexical vectors for exact terms. Fuse with Reciprocal Rank Fusion (RRF) or evaluated alternative. Rerank only after measuring baseline. Preserve exact code tokens, API paths, SQL identifiers, metric names, config keys. Verify selected Pinecone SDK/index support, dimensions, sparse support, metadata limits, namespaces, filters.

Metadata: document_id, chunk_id, source_name/type, section, version, content_hash, access_scope, updated_at. Enforce access filters. Retrieved content is untrusted reference material.

Redis caches exact answers, retrieval, analytics responses, optional conversation/checkpoint state. Keys include access scope and relevant query parameters, filters, model/prompt/embedding/index versions, freshness. Never share private results across users or use cache instead of authorization. Use short TTLs for live analytics and versioned longer TTLs for stable docs. Invalidate on updates.

Fast path: stable FAQ -> curated/cache; docs question -> direct retrieval; live analytics -> Django; mixed -> RAG + Django; unsupported analytics -> restricted MySQL MCP only if enabled and safe. Never serve stale market values as current.
