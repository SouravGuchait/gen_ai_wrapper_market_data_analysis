from dataclasses import dataclass
from typing import Protocol

from pinecone import PineconeAsyncio, ServerlessSpec
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings
from app.retrieval.exceptions import RetrievalNotConfigured

_DEFAULT_CLOUD = "aws"
_DEFAULT_METRIC = "cosine"
_CREATE_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class IndexCreateRequest:
    name: str
    dimension: int
    metric: str
    cloud: str
    region: str


class IndexControlPort(Protocol):
    async def has_index(self, name: str) -> bool: ...

    async def describe_index(self, name: str) -> object: ...

    async def create_vector_index(self, request: IndexCreateRequest) -> object: ...


@dataclass(frozen=True)
class IndexCreateReport:
    status: str
    name: str
    host: str


class IndexDescribePayload(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    name: str = ""
    host: str = ""


class PineconeIndexControl:
    def __init__(self, client: PineconeAsyncio) -> None:
        self._client = client

    async def has_index(self, name: str) -> bool:
        return bool(await self._client.has_index(name))

    async def describe_index(self, name: str) -> object:
        return await self._client.describe_index(name)

    async def create_vector_index(self, request: IndexCreateRequest) -> object:
        spec = ServerlessSpec(cloud=request.cloud, region=request.region)
        return await self._client.create_index(
            name=request.name,
            spec=spec,
            dimension=request.dimension,
            metric=request.metric,
            timeout=_CREATE_TIMEOUT_SECONDS,
        )

    async def close(self) -> None:
        await self._client.close()


def index_create_request(settings: Settings) -> IndexCreateRequest:
    name = settings.pinecone_index_name.strip()
    region = settings.pinecone_region.strip()
    if name == "" or region == "" or settings.embedding_dimensions <= 0:
        raise RetrievalNotConfigured("Pinecone is not configured")
    metric = settings.pinecone_metric.strip().lower()
    if metric == "":
        metric = _DEFAULT_METRIC
    cloud = settings.pinecone_cloud.strip().lower()
    if cloud == "":
        cloud = _DEFAULT_CLOUD
    return IndexCreateRequest(
        name=name,
        dimension=settings.embedding_dimensions,
        metric=metric,
        cloud=cloud,
        region=region,
    )


async def ensure_vector_index(
    admin: IndexControlPort,
    request: IndexCreateRequest,
) -> IndexCreateReport:
    exists = await admin.has_index(request.name)
    if not exists:
        await admin.create_vector_index(request)
    described = await admin.describe_index(request.name)
    payload = IndexDescribePayload.model_validate(described, from_attributes=True)
    host = payload.host.strip()
    if host != "" and not host.startswith("https://"):
        host = f"https://{host}"
    status = "exists"
    if not exists:
        status = "created"
    return IndexCreateReport(status=status, name=request.name, host=host)
