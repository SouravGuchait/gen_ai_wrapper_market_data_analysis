import os
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

from pydantic import AliasChoices, Field, HttpUrl, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


def _env_file() -> str | None:
    configured = os.getenv("APP_ENV_FILE", "").strip()
    candidates = [
        Path(configured) if configured else None,
        Path.home() / ".config" / "env_vars" / "dev-ai.env",
        Path(".env"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return str(candidate)
    return None


class Settings(BaseSettings):
    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )
    app_name: str = "Market Data AI Service"
    environment: str = "development"
    log_level: str = Field(
        default="INFO",
        pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$",
    )
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8002, ge=1, le=65535)
    django_api_base_url: HttpUrl = HttpUrl(
        os.getenv("DJANGO_API_BASE_URL", "http://127.0.0.1:8501/")
    )
    django_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    django_max_response_bytes: int = Field(default=1_048_576, gt=0, le=10_485_760)
    # Override Host when base URL host is not in Django ALLOWED_HOSTS
    # (e.g. Docker uses host.docker.internal but Django allows 127.0.0.1).
    django_api_host_header: str | None = None
    log_file_path: str = Field(default="/var/log/ai/app.log", min_length=1)
    llm_provider: str = Field(default="", max_length=64)
    llm_model_id: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_base_url: str = ""
    llm_temperature: float = Field(default=0.2, ge=0, le=2)
    llm_max_output_tokens: int = Field(default=2048, ge=1, le=8192)
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    llm_max_retries: int = Field(default=1, ge=0, le=2)
    llm_rate_limit_requests: int = Field(default=30, ge=1, le=1000)
    llm_rate_limit_window_seconds: float = Field(default=60.0, gt=0, le=3600)
    max_prompt_chars: int = Field(default=4000, ge=1, le=32000)
    rule_reuse_similarity_threshold: float = Field(default=0.95, ge=0, le=1)
    max_rule_generation_retries: int = Field(default=2, ge=0, le=2)
    max_workflow_steps: int = Field(default=16, ge=1, le=64)
    max_tool_executions: int = Field(default=3, ge=1, le=10)
    redis_url: str = ""
    cache_enabled: bool = False
    redis_cache_url: str = ""
    cache_answer_ttl_seconds: int = Field(default=3600, ge=1, le=86_400)
    cache_retrieval_ttl_seconds: int = Field(default=1800, ge=1, le=86_400)
    cache_analytics_ttl_seconds: int = Field(default=60, ge=1, le=3600)
    cache_conversation_ttl_seconds: int = Field(default=1800, ge=1, le=86_400)
    cache_timeout_seconds: float = Field(default=0.3, gt=0, le=5)
    cache_lock_seconds: int = Field(default=8, ge=1, le=60)
    cache_prompt_version: str = ""
    cache_knowledge_version: str = "1"
    cache_analytics_version: str = "1"
    mysql_mcp_enabled: bool = False
    mysql_mcp_url: str = ""
    mysql_mcp_listen_host: str = "127.0.0.1"
    mysql_mcp_listen_port: int = Field(default=8765, ge=1, le=65535)
    mysql_mcp_host: str = ""
    mysql_mcp_port: int = Field(default=3306, ge=1, le=65535)
    mysql_mcp_user: str = ""
    mysql_mcp_password: SecretStr = SecretStr("")
    mysql_mcp_database: str = ""
    mysql_mcp_query_timeout_seconds: float = Field(default=5.0, gt=0, le=30)
    mysql_mcp_max_rows: int = Field(default=100, ge=1, le=1000)
    mysql_mcp_max_response_bytes: int = Field(default=65536, ge=256, le=1_048_576)
    mysql_mcp_max_query_chars: int = Field(default=2000, ge=40, le=8000)
    mysql_mcp_max_joins: int = Field(default=3, ge=0, le=8)
    mysql_mcp_approval_ttl_seconds: int = Field(default=600, ge=30, le=86_400)
    mysql_mcp_approval_db_path: str = "logs/mysql_approvals.sqlite"
    mysql_mcp_approved_schema: str = ""
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = ""
    openrouter_http_referer: str = ""
    openrouter_app_title: str = ""
    pinecone_api_key: SecretStr = SecretStr("")
    pinecone_index_name: str = Field(
        default="",
        validation_alias=AliasChoices(
            "pinecone_index_name",
            "PINECONE_INDEX_NAME",
            "INDEX_NAME",
        ),
    )
    pinecone_rules_index_name: str = "market-data-approved-rules"
    pinecone_host: str = ""
    pinecone_cloud: str = Field(
        default="",
        validation_alias=AliasChoices("pinecone_cloud", "PINECONE_CLOUD", "CLOUD"),
    )
    pinecone_region: str = ""
    pinecone_namespace: str = ""
    pinecone_metric: str = ""
    embedding_provider: str = Field(default="", max_length=64)
    embedding_model_id: str = ""
    sparse_embedding_model_id: str = ""
    embedding_dimensions: int = Field(default=0, ge=0, le=8192)
    embedding_batch_size: int = Field(default=32, ge=1, le=96)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    rag_chunk_size: int = Field(default=1200, ge=200, le=8000)
    rag_chunk_overlap: int = Field(default=150, ge=0, le=2000)
    rag_dense_top_k: int = Field(default=20, ge=1, le=100)
    rag_sparse_top_k: int = Field(default=20, ge=1, le=100)
    rag_final_top_k: int = Field(default=8, ge=1, le=50)
    rag_rrf_k: int = Field(default=60, ge=1, le=200)
    rag_dense_weight: float = Field(default=1.0, ge=0, le=10)
    rag_sparse_weight: float = Field(default=1.0, ge=0, le=10)
    rag_minimum_score: float = Field(default=0.0, ge=0, le=10)
    rag_maximum_context_tokens: int = Field(default=3000, ge=64, le=32000)
    rag_token_encoding: str = "cl100k_base"
    rag_approved_sources: str = (
        "rag_docs/ARCHITECTURE.md,rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md,"
        "rag_docs/SELF_IMPROVEMENT.md,rag_docs/ANALYTICS_BUSINESS_LOGIC.md,"
        "rag_docs/VALIDATION_RULE_GUIDE.md,rag_docs/USER_ANALYTICS_GUIDANCE.md,"
        "rag_docs/RETRIEVAL_AND_CACHE.md,rag_docs/MARKET_DATA_CONTEXT.md,"
        "rag_docs/PORTFOLIO_AND_CATALOUGE_GUIDE.md"
    )

    @field_validator("llm_provider", "embedding_provider", mode="before")
    @classmethod
    def normalize_provider_name(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("pinecone_rules_index_name", mode="before")
    @classmethod
    def default_rules_index_name(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() != "":
            return value.strip()
        return "market-data-approved-rules"

    @field_validator("pinecone_index_name", mode="before")
    @classmethod
    def fallback_index_name(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() != "":
            return value.strip()
        named = os.getenv("PINECONE_INDEX_NAME", "").strip()
        if named != "":
            return named
        return os.getenv("INDEX_NAME", "").strip()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        del dotenv_settings
        env_file = _env_file()
        if env_file is None:
            return init_settings, env_settings, file_secret_settings
        return (
            init_settings,
            env_settings,
            DotEnvSettingsSource(
                settings_cls,
                env_file=env_file,
                env_file_encoding="utf-8",
            ),
            file_secret_settings,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
