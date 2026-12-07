import logging
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from pydantic import ValidationError

from app.cache.factory import load_cache
from app.cache.retrieval import CachingRetriever, RetrievalIdentity
from app.clients.django import DjangoAPIError, DjangoClient
from app.core.config import Settings, get_settings
from app.core.request_id import read_request_id
from app.llm.exceptions import LLMError
from app.llm.factory import create_llm_provider
from app.llm.providers.openai_compatible import OpenAICompatibleProvider
from app.llm.rate_limit import RateLimiter
from app.retrieval.exceptions import RetrievalError, RetrievalNotConfigured
from app.retrieval.factory import RetrievalResources, create_retrieval_resources
from app.retrieval.service import ChunkRetriever
from app.rules.factory import RuleRuntimeCache
from app.rules.history import DjangoRuleHistory
from app.rules.interpreter import RuleInterpreterService
from app.rules.reader import DjangoApprovedRuleReader
from app.rules.service import ApprovedRuleSyncService, RuleContextSearchService
from app.schemas.django_user import DjangoAuthMe
from app.security.pipeline import GuardrailPipeline

logger = logging.getLogger(__name__)

_BEARER_PART_COUNT = 2


def get_django_client(request: Request) -> DjangoClient:
    client = getattr(request.app.state, "django_client", None)
    if not isinstance(client, DjangoClient):
        raise RuntimeError("Django client is not configured")
    return client


async def get_current_django_user(request: Request) -> DjangoAuthMe:
    parts = request.headers.get("authorization", "").split()
    if len(parts) != _BEARER_PART_COUNT or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    client = get_django_client(request)

    try:
        response = await client.request(
            "GET",
            "api/v1/auth/me/",
            headers={"Authorization": f"Bearer {parts[1]}"},
        )
    except DjangoAPIError as exc:
        if exc.status_code in (401, 403):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired access token",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        if (
            exc.status_code == 0
            or exc.status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR
            or exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication service unavailable",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to verify credentials",
        ) from exc

    try:
        return DjangoAuthMe.model_validate_json(response.content)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Authentication service returned an invalid response",
        ) from exc


def get_llm_provider(request: Request) -> OpenAICompatibleProvider:
    current = getattr(request.app.state, "llm_provider", None)
    if isinstance(current, OpenAICompatibleProvider):
        return current
    try:
        provider = create_llm_provider(get_settings())
    except LLMError as exc:
        logger.info(
            "llm_rejected request_id=%s error=%s",
            read_request_id(request),
            type(exc).__name__,
        )
        raise
    request.app.state.llm_provider = provider
    return provider


def get_llm_rate_limiter(request: Request) -> RateLimiter:
    current = getattr(request.app.state, "llm_rate_limiter", None)
    if isinstance(current, RateLimiter):
        return current
    settings = get_settings()
    limiter = RateLimiter(
        settings.llm_rate_limit_requests,
        settings.llm_rate_limit_window_seconds,
    )
    request.app.state.llm_rate_limiter = limiter
    return limiter


async def get_retrieval_resources(request: Request) -> RetrievalResources:
    current = getattr(request.app.state, "retrieval_resources", None)
    if isinstance(current, RetrievalResources):
        return current
    try:
        resources = create_retrieval_resources(get_settings())
    except RetrievalError:
        logger.info(
            "rag_rejected request_id=%s",
            read_request_id(request),
        )
        raise
    resources.retriever = _cached_retriever(request, resources.retriever)
    request.app.state.retrieval_resources = resources
    return resources


def _cached_retriever(request: Request, retriever: ChunkRetriever) -> ChunkRetriever:
    store, metrics = load_cache(request)
    if not store.enabled:
        return retriever
    settings = get_settings()
    identity = RetrievalIdentity(
        embedding_model_id=settings.embedding_model_id,
        sparse_model_id=settings.sparse_embedding_model_id,
        index_name=settings.pinecone_index_name,
        namespace=settings.pinecone_namespace,
        knowledge_version=settings.cache_knowledge_version,
        dense_top_k=settings.rag_dense_top_k,
        sparse_top_k=settings.rag_sparse_top_k,
        final_top_k=settings.rag_final_top_k,
        rrf_k=settings.rag_rrf_k,
    )
    return CachingRetriever(
        retriever,
        store,
        identity,
        settings.cache_retrieval_ttl_seconds,
        metrics,
    )


def require_django_staff(
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
) -> DjangoAuthMe:
    if user.has_staff_access():
        return user
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Administrator role required",
    )


@dataclass
class RagQueryBundle:
    user: DjangoAuthMe
    resources: RetrievalResources
    provider: OpenAICompatibleProvider
    limiter: RateLimiter


async def get_chat_retriever(request: Request) -> ChunkRetriever | None:
    try:
        return await get_optional_retriever(request)
    except RetrievalError:
        logger.info("chat_retrieval_unavailable request_id=%s", read_request_id(request))
        return None


async def get_optional_retriever(request: Request) -> ChunkRetriever | None:
    try:
        resources = await get_retrieval_resources(request)
    except RetrievalNotConfigured:
        return None
    return resources.retriever


@dataclass
class AnalyticsBundle:
    user: DjangoAuthMe
    provider: OpenAICompatibleProvider
    limiter: RateLimiter
    client: DjangoClient
    retriever: ChunkRetriever | None


def get_analytics_bundle(
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
    provider: Annotated[OpenAICompatibleProvider, Depends(get_llm_provider)],
    limiter: Annotated[RateLimiter, Depends(get_llm_rate_limiter)],
    client: Annotated[DjangoClient, Depends(get_django_client)],
    retriever: Annotated[ChunkRetriever | None, Depends(get_optional_retriever)],
) -> AnalyticsBundle:
    return AnalyticsBundle(
        user=user,
        provider=provider,
        limiter=limiter,
        client=client,
        retriever=retriever,
    )


@dataclass
class ChatBundle:
    user: DjangoAuthMe
    limiter: RateLimiter
    retriever: ChunkRetriever | None
    client: DjangoClient
    request: Request

    @property
    def provider(self) -> OpenAICompatibleProvider:
        return get_llm_provider(self.request)


def get_chat_bundle(
    request: Request,
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
    limiter: Annotated[RateLimiter, Depends(get_llm_rate_limiter)],
    retriever: Annotated[ChunkRetriever | None, Depends(get_chat_retriever)],
    client: Annotated[DjangoClient, Depends(get_django_client)],
) -> ChatBundle:
    return ChatBundle(
        user=user,
        limiter=limiter,
        retriever=retriever,
        client=client,
        request=request,
    )


class RuleModelGateway:
    """Opens the configured chat model only when interpretation needs a new rule."""

    def __init__(self, request: Request, settings: Settings, limiter: RateLimiter) -> None:
        self._request = request
        self.limiter = limiter
        self.temperature = settings.llm_temperature
        self.max_output_tokens = settings.llm_max_output_tokens
        self.timeout_seconds = settings.llm_timeout_seconds
        self.max_retries = settings.max_rule_generation_retries
        self.similarity_threshold = settings.rule_reuse_similarity_threshold

    def compiler(self) -> OpenAICompatibleProvider:
        return get_llm_provider(self._request)


def get_rule_interpreter(request: Request) -> RuleInterpreterService:
    settings = get_settings()
    cache = getattr(request.app.state, "rule_runtime_cache", None)
    if not isinstance(cache, RuleRuntimeCache):
        cache = RuleRuntimeCache(settings)
        request.app.state.rule_runtime_cache = cache
    return RuleInterpreterService(
        DjangoRuleHistory(get_django_client(request)),
        GuardrailPipeline(settings.max_prompt_chars),
        RuleContextSearchService(cache),
        RuleModelGateway(request, settings, get_llm_rate_limiter(request)),
    )


def get_approved_rule_sync(request: Request) -> ApprovedRuleSyncService:
    cache = getattr(request.app.state, "rule_runtime_cache", None)
    if not isinstance(cache, RuleRuntimeCache):
        cache = RuleRuntimeCache(get_settings())
        request.app.state.rule_runtime_cache = cache
    return ApprovedRuleSyncService(DjangoApprovedRuleReader(get_django_client(request)), cache)


def get_rag_query_bundle(
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
    resources: Annotated[RetrievalResources, Depends(get_retrieval_resources)],
    provider: Annotated[OpenAICompatibleProvider, Depends(get_llm_provider)],
    limiter: Annotated[RateLimiter, Depends(get_llm_rate_limiter)],
) -> RagQueryBundle:
    return RagQueryBundle(user=user, resources=resources, provider=provider, limiter=limiter)
