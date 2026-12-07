import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes.analytics import router as analytics_router
from app.api.routes.chat import router as assistant_router
from app.api.routes.health import router as health_router
from app.api.routes.mysql import router as mysql_router
from app.api.routes.rag import router as rag_router
from app.api.routes.rules import router as rules_router
from app.cache.factory import open_cache
from app.cache.memory import FailingCacheStore, MemoryCacheStore, NullCacheStore
from app.cache.redis_store import RedisCacheStore
from app.clients.django import DjangoClient
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.request_id import RequestIDMiddleware
from app.llm.exceptions import LLMError
from app.llm.http import http_error
from app.llm.providers.openai_compatible import OpenAICompatibleProvider
from app.mcp.exceptions import MysqlFallbackError
from app.mcp.http import mysql_http_error
from app.retrieval.exceptions import RetrievalError
from app.retrieval.factory import RetrievalResources
from app.retrieval.http import retrieval_http_error
from app.rules.exceptions import RuleError
from app.rules.factory import RuleRuntimeCache
from app.rules.http import rule_http_error
from app.security.exceptions import BLOCKED_REASON, GuardrailBlocked
from app.tools.errors import AnalyticsUpstreamError


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
    settings = get_settings()
    # Match Django: /var/log/... is for containers; local/CI may lack permission.
    configure_logging(
        settings.log_level,
        settings.log_file_path,
        allow_fallback=settings.environment == "development",
    )
    existing = getattr(application.state, "django_client", None)
    if isinstance(existing, DjangoClient):
        client = existing
    else:
        client = DjangoClient(
            str(settings.django_api_base_url),
            timeout_seconds=settings.django_timeout_seconds,
            max_response_bytes=settings.django_max_response_bytes,
            host_header=settings.django_api_host_header,
        )
    application.state.django_client = client
    if getattr(application.state, "cache_store", None) is None:
        store, metrics = open_cache(settings)
        application.state.cache_store = store
        application.state.cache_metrics = metrics
    logging.getLogger(__name__).info(
        "Application started", extra={"environment": settings.environment}
    )
    try:
        yield
    finally:
        await client.aclose()
        await _close_cache(application)
        await _close_llm_provider(application)
        await _close_retrieval_resources(application)
        await _close_rule_resources(application)


PREFIX = "/api/v1"


def create_app() -> FastAPI:
    application = FastAPI(title="Market Data AI Service", lifespan=lifespan)
    application.add_middleware(RequestIDMiddleware)
    application.add_exception_handler(LLMError, handle_llm_error)
    application.add_exception_handler(GuardrailBlocked, handle_guardrail_block)
    application.add_exception_handler(RetrievalError, handle_retrieval_error)
    application.add_exception_handler(RuleError, handle_rule_error)
    application.add_exception_handler(AnalyticsUpstreamError, handle_analytics_upstream)
    application.add_exception_handler(MysqlFallbackError, handle_mysql_error)
    application.include_router(health_router)
    application.include_router(assistant_router, prefix=PREFIX)
    application.include_router(analytics_router, prefix=PREFIX)
    application.include_router(rag_router, prefix=PREFIX)
    application.include_router(rules_router, prefix=PREFIX)
    application.include_router(mysql_router, prefix=PREFIX)
    return application


async def handle_guardrail_block(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"success": False, "data": None, "errors": [BLOCKED_REASON]},
    )


async def handle_analytics_upstream(_request: Request, exc: Exception) -> JSONResponse:
    error = AnalyticsUpstreamError(HTTPStatus.BAD_GATEWAY, "Analytics request failed")
    if isinstance(exc, AnalyticsUpstreamError):
        error = exc
    headers: dict[str, str] = {}
    if error.status_code == HTTPStatus.UNAUTHORIZED:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(
        status_code=error.status_code,
        content={"success": False, "data": None, "errors": [error.message]},
        headers=headers,
    )


async def handle_mysql_error(_request: Request, exc: Exception) -> JSONResponse:
    error = exc if isinstance(exc, MysqlFallbackError) else MysqlFallbackError("failed", "failed")
    status_code, message = mysql_http_error(error)
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "data": None, "errors": [message]},
    )


async def handle_llm_error(_request: Request, exc: Exception) -> JSONResponse:
    error = LLMError("LLM provider request failed")
    if isinstance(exc, LLMError):
        error = exc
    status_code, message = http_error(error)
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "data": None, "errors": [message]},
    )


async def _close_cache(application: FastAPI) -> None:
    store = getattr(application.state, "cache_store", None)
    if isinstance(store, RedisCacheStore | NullCacheStore | MemoryCacheStore | FailingCacheStore):
        await store.aclose()


async def _close_llm_provider(application: FastAPI) -> None:
    llm_provider = getattr(application.state, "llm_provider", None)
    if isinstance(llm_provider, OpenAICompatibleProvider):
        await llm_provider.aclose()


async def handle_rule_error(_request: Request, exc: Exception) -> JSONResponse:
    error = RuleError("Approved rule sync failed")
    if isinstance(exc, RuleError):
        error = exc
    status_code, message = rule_http_error(error)
    headers: dict[str, str] = {}
    if status_code == HTTPStatus.UNAUTHORIZED:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "data": None, "errors": [message]},
        headers=headers,
    )


async def handle_retrieval_error(_request: Request, exc: Exception) -> JSONResponse:
    error = RetrievalError("Retrieval request failed")
    if isinstance(exc, RetrievalError):
        error = exc
    status_code, message = retrieval_http_error(error)
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "data": None, "errors": [message]},
    )


async def _close_rule_resources(application: FastAPI) -> None:
    cache = getattr(application.state, "rule_runtime_cache", None)
    if isinstance(cache, RuleRuntimeCache):
        await cache.aclose()


async def _close_retrieval_resources(application: FastAPI) -> None:
    resources = getattr(application.state, "retrieval_resources", None)
    if isinstance(resources, RetrievalResources):
        await resources.aclose()


app = create_app()
