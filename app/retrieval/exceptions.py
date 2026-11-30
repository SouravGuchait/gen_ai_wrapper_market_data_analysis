class RetrievalError(Exception):
    """Safe retrieval failure. The message must never include credentials."""


class RetrievalNotConfigured(RetrievalError):
    """Pinecone or embedding settings are missing."""


class UnsupportedEmbeddingProvider(RetrievalError):
    """EMBEDDING_PROVIDER is not one of the configured providers."""


class PineconeAuthenticationError(RetrievalError):
    """Pinecone rejected the configured credentials."""


class PineconeUnavailable(RetrievalError):
    """Pinecone could not be reached or returned a server error."""


class IndexDimensionMismatch(RetrievalError):
    """The Pinecone index dimension does not match the embedding model."""


class EmbeddingError(RetrievalError):
    """The embedding provider returned an unusable response."""


class EmbeddingDimensionMismatch(RetrievalError):
    """An embedding vector does not match the configured dimension."""


class SourceNotApproved(RetrievalError):
    """The file is outside the approved knowledge sources."""


class SensitiveContentError(RetrievalError):
    """The document looks like it contains secrets or credentials."""


class DisclosureBlocked(RetrievalError):
    """The question asks for source code, repository paths, or credentials."""
