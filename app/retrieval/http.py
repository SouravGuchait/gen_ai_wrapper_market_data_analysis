from app.retrieval.exceptions import (
    DisclosureBlocked,
    EmbeddingDimensionMismatch,
    EmbeddingError,
    IndexDimensionMismatch,
    PineconeAuthenticationError,
    PineconeUnavailable,
    RetrievalError,
    RetrievalNotConfigured,
    SensitiveContentError,
    SourceNotApproved,
    UnsupportedEmbeddingProvider,
)

_HTTP_ERRORS: dict[type[RetrievalError], tuple[int, str]] = {
    RetrievalNotConfigured: (503, "Pinecone is not configured"),
    UnsupportedEmbeddingProvider: (503, "Embedding provider is not supported"),
    PineconeAuthenticationError: (502, "Pinecone rejected the credentials"),
    PineconeUnavailable: (503, "Pinecone is unavailable"),
    IndexDimensionMismatch: (503, "Pinecone index dimension does not match the embedding model"),
    EmbeddingError: (502, "Embedding provider returned an invalid response"),
    EmbeddingDimensionMismatch: (
        503,
        "Embedding dimension does not match the configured index",
    ),
    SourceNotApproved: (400, "Source is not an approved knowledge document"),
    SensitiveContentError: (400, "Document failed the sensitive information scan"),
    DisclosureBlocked: (400, "This assistant cannot disclose source code or credentials."),
}


def retrieval_http_error(error: RetrievalError) -> tuple[int, str]:
    mapped = _HTTP_ERRORS.get(type(error))
    if mapped is None:
        return (502, "Retrieval request failed")
    return mapped
