import pytest

from app.core.config import Settings
from app.retrieval.exceptions import RetrievalNotConfigured, UnsupportedEmbeddingProvider
from app.retrieval.factory import create_retrieval_resources


def test_missing_pinecone_settings_do_not_open_a_client() -> None:
    settings = Settings.model_validate(
        {
            "pinecone_api_key": "",
            "pinecone_host": "",
            "pinecone_index_name": "",
            "embedding_provider": "",
        }
    )
    with pytest.raises(RetrievalNotConfigured):
        create_retrieval_resources(settings)


def test_unsupported_embedding_provider_is_rejected() -> None:
    settings = Settings.model_validate(
        {
            "pinecone_api_key": "pcsk_test",
            "pinecone_host": "https://example.invalid",
            "INDEX_NAME": "market-data-knowledge",
            "embedding_provider": "openai",
            "embedding_model_id": "text-embedding-3-small",
            "sparse_embedding_model_id": "pinecone-sparse-english-v0",
            "embedding_dimensions": 1024,
        }
    )
    with pytest.raises(UnsupportedEmbeddingProvider):
        create_retrieval_resources(settings)
