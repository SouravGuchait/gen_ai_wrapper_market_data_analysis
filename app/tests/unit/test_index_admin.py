import asyncio

import pytest

from app.core.config import Settings
from app.retrieval.exceptions import RetrievalNotConfigured
from app.retrieval.index_admin import (
    IndexCreateRequest,
    ensure_vector_index,
    index_create_request,
)


class _FakeAdmin:
    def __init__(self, exists: bool, host: str) -> None:
        self.exists = exists
        self.host = host
        self.created: IndexCreateRequest | None = None

    async def has_index(self, name: str) -> bool:
        del name
        return self.exists

    async def describe_index(self, name: str) -> object:
        return {"name": name, "host": self.host}

    async def create_vector_index(self, request: IndexCreateRequest) -> object:
        self.created = request
        self.exists = True
        return {"name": request.name}


def test_index_create_request_uses_vector_settings() -> None:
    settings = Settings.model_validate(
        {
            "PINECONE_INDEX_NAME": "market-data-knowledge",
            "embedding_dimensions": 1024,
            "pinecone_metric": "cosine",
            "pinecone_cloud": "AWS",
            "pinecone_region": "us-east-1",
        }
    )
    request = index_create_request(settings)
    assert request.name == "market-data-knowledge"
    assert request.dimension == 1024
    assert request.metric == "cosine"
    assert request.cloud == "aws"
    assert request.region == "us-east-1"


def test_index_create_request_requires_name_region_and_dimensions() -> None:
    settings = Settings.model_validate(
        {
            "PINECONE_INDEX_NAME": "",
            "embedding_dimensions": 0,
            "pinecone_region": "",
        }
    )
    with pytest.raises(RetrievalNotConfigured):
        index_create_request(settings)


def test_ensure_vector_index_creates_when_missing() -> None:
    admin = _FakeAdmin(exists=False, host="example.svc.pinecone.io")
    request = IndexCreateRequest(
        name="market-data-knowledge",
        dimension=1024,
        metric="cosine",
        cloud="aws",
        region="us-east-1",
    )
    report = asyncio.run(ensure_vector_index(admin, request))
    assert report.status == "created"
    assert report.host == "https://example.svc.pinecone.io"
    assert admin.created == request


def test_ensure_vector_index_does_not_replace_an_existing_index() -> None:
    admin = _FakeAdmin(exists=True, host="https://example.svc.pinecone.io")
    request = IndexCreateRequest(
        name="market-data-knowledge",
        dimension=1024,
        metric="cosine",
        cloud="aws",
        region="us-east-1",
    )
    report = asyncio.run(ensure_vector_index(admin, request))
    assert report.status == "exists"
    assert report.host == "https://example.svc.pinecone.io"
    assert admin.created is None
