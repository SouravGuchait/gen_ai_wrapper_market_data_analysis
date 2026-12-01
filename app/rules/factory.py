import asyncio
from typing import ClassVar

from pinecone import PineconeAsyncio
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings
from app.retrieval.embeddings import InferencePort, PineconeEmbeddingClient
from app.retrieval.exceptions import (
    IndexDimensionMismatch,
    RetrievalNotConfigured,
    UnsupportedEmbeddingProvider,
)
from app.retrieval.factory import InferenceAdapter
from app.retrieval.index_admin import (
    IndexControlPort,
    IndexCreateReport,
    IndexCreateRequest,
    PineconeIndexControl,
    ensure_vector_index,
)
from app.retrieval.schemas import EmbeddingConfig
from app.rules.ports import RuleRuntime
from app.rules.store import RULES_NAMESPACE, PineconeRuleIndex, PineconeRuleStore

_DEFAULT_CLOUD = "aws"


class RulesIndexDescription(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", from_attributes=True)

    host: str = ""
    dimension: int = 0


class RuleRuntimeCache:
    """Opens the rules index on the first approved upsert or search."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._runtime: RuleRuntime | None = None
        self._lock = asyncio.Lock()

    @property
    def index_name(self) -> str:
        return self._settings.pinecone_rules_index_name

    async def open(self) -> RuleRuntime:
        current = self._runtime
        if current is not None:
            return current
        async with self._lock:
            return await self._open_locked()

    async def _open_locked(self) -> RuleRuntime:
        current = self._runtime
        if current is not None:
            return current
        created = await connect_rules_index(self._settings)
        self._runtime = created
        return created

    async def aclose(self) -> None:
        current = self._runtime
        self._runtime = None
        if current is not None:
            await current.aclose()


def rules_index_request(settings: Settings) -> IndexCreateRequest:
    name = settings.pinecone_rules_index_name.strip()
    region = settings.pinecone_region.strip()
    if name == "" or region == "" or settings.embedding_dimensions <= 0:
        raise RetrievalNotConfigured("Pinecone is not configured")
    cloud = settings.pinecone_cloud.strip().lower()
    if cloud == "":
        cloud = _DEFAULT_CLOUD
    return IndexCreateRequest(
        name=name,
        dimension=settings.embedding_dimensions,
        metric="cosine",
        cloud=cloud,
        region=region,
    )


def rules_embedding_config(settings: Settings) -> EmbeddingConfig:
    provider = settings.embedding_provider.strip().lower()
    model = settings.embedding_model_id.strip()
    if provider == "" or model == "" or settings.embedding_dimensions <= 0:
        raise RetrievalNotConfigured("Embedding provider is not configured")
    if provider != "pinecone":
        raise UnsupportedEmbeddingProvider("Embedding provider is not supported")
    sparse = settings.sparse_embedding_model_id.strip()
    if sparse == "":
        sparse = model
    return EmbeddingConfig(
        provider=provider,
        model_id=model,
        sparse_model_id=sparse,
        dimensions=settings.embedding_dimensions,
        batch_size=settings.embedding_batch_size,
        timeout_seconds=settings.embedding_timeout_seconds,
    )


def require_rules_dimension(described: object, expected: int) -> None:
    payload = RulesIndexDescription.model_validate(described, from_attributes=True)
    if payload.dimension not in {0, expected}:
        raise IndexDimensionMismatch("Pinecone index dimension does not match the embedding model")


async def prepare_rules_index(
    admin: IndexControlPort,
    request: IndexCreateRequest,
) -> IndexCreateReport:
    report = await ensure_vector_index(admin, request)
    described = await admin.describe_index(request.name)
    require_rules_dimension(described, request.dimension)
    if report.host == "":
        raise RetrievalNotConfigured("Pinecone is not configured")
    return report


async def connect_rules_index(settings: Settings) -> RuleRuntime:
    request = rules_index_request(settings)
    client = _pinecone_client(settings)
    try:
        report = await _describe_ready(client, request)
        runtime = _build_runtime(client, settings, request, report.host)
        await runtime.store.assert_dimension()
    except Exception:
        await client.close()
        raise
    return runtime


async def create_rules_index(settings: Settings) -> IndexCreateReport:
    request = rules_index_request(settings)
    client = _pinecone_client(settings)
    admin = PineconeIndexControl(client)
    try:
        return await prepare_rules_index(admin, request)
    finally:
        await admin.close()


def _pinecone_client(settings: Settings) -> PineconeAsyncio:
    key = settings.pinecone_api_key.get_secret_value().strip()
    if key == "":
        raise RetrievalNotConfigured("Pinecone is not configured")
    return PineconeAsyncio(api_key=key)


async def _describe_ready(
    client: PineconeAsyncio, request: IndexCreateRequest
) -> IndexCreateReport:
    admin = PineconeIndexControl(client)
    return await prepare_rules_index(admin, request)


def _build_runtime(
    client: PineconeAsyncio,
    settings: Settings,
    request: IndexCreateRequest,
    host: str,
) -> RuleRuntime:
    index = client.IndexAsyncio(host=host)
    adapter = PineconeRuleIndex(index)
    inference: InferencePort = InferenceAdapter(client.inference)
    embedder = PineconeEmbeddingClient(inference, rules_embedding_config(settings))
    store = PineconeRuleStore(adapter, RULES_NAMESPACE, request.dimension)
    return RuleRuntime(
        embedder=embedder,
        store=store,
        index_name=request.name,
        dimensions=request.dimension,
        closers=(adapter, client),
    )
