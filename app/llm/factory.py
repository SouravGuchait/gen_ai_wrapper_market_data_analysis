import asyncio

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.core.config import Settings
from app.llm.model_config import provider_config
from app.llm.providers.openai_compatible import OpenAICompatibleProvider

__all__ = ["create_llm_provider", "provider_config"]


def create_llm_provider(settings: Settings) -> OpenAICompatibleProvider:
    config = provider_config(settings)
    model = ChatOpenAI(
        model=config.model_id,
        api_key=SecretStr(config.api_key),
        base_url=config.base_url,
        temperature=settings.llm_temperature,
        timeout=config.timeout_seconds,
        max_retries=0,
        default_headers=dict(config.extra_headers),
        extra_body=(
            {"reasoning": {"enabled": True}} if config.provider_name == "openrouter" else None
        ),
    )
    model.max_tokens = settings.llm_max_output_tokens
    return OpenAICompatibleProvider(config, model, asyncio.sleep)
