import argparse
import asyncio
import logging
import os
import sys
from uuid import UUID, uuid4

from app.clients.django import DjangoClient
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.retrieval.exceptions import RetrievalError, RetrievalNotConfigured
from app.rules.exceptions import RuleError
from app.rules.factory import RuleRuntimeCache, create_rules_index
from app.rules.reader import DjangoApprovedRuleReader, read_current_user
from app.rules.schemas import RuleSyncResult
from app.rules.service import ApprovedRuleSyncService
from app.services.llm_service import audit_user_id

logger = logging.getLogger(__name__)


async def upsert_approved_rule(configuration_id: str) -> RuleSyncResult:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_file_path, allow_fallback=True)
    token = os.environ.get("DJANGO_ACCESS_TOKEN", "").strip()
    if token == "":
        raise RetrievalNotConfigured("Django access token is not configured")
    client = _django_client(settings)
    try:
        return await _sync_with_client(settings, client, configuration_id, f"Bearer {token}")
    finally:
        await client.aclose()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _dispatch(args.action, _configuration_id(args))
    except RetrievalNotConfigured:
        logger.error("rules_sync_not_configured")
        return 2
    except (RuleError, RetrievalError):
        logger.error("rules_sync_failed")
        return 1


def _dispatch(action: str, configuration_id: str) -> int:
    if action == "create-index":
        return _run_create()
    return _run_upsert(configuration_id)


def _configuration_id(args: argparse.Namespace) -> str:
    value = getattr(args, "configuration_id", "")
    if isinstance(value, str):
        return value
    return ""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sync approved validation rules to Pinecone.")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("create-index")
    upsert = commands.add_parser("upsert")
    upsert.add_argument("--configuration-id", required=True)
    return parser


def _run_create() -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_file_path, allow_fallback=True)
    report = asyncio.run(create_rules_index(settings))
    logger.info(
        "rules_index_report status=%s name=%s host=%s",
        report.status,
        report.name,
        report.host,
    )
    return 0


def _run_upsert(configuration_id: str) -> int:
    try:
        cleaned = str(UUID(configuration_id.strip()))
    except ValueError:
        logger.error("rules_sync_invalid_configuration")
        return 2
    result = asyncio.run(upsert_approved_rule(cleaned))
    logger.info(
        "rules_sync_result status=%s configuration_id=%s version=%s index_name=%s",
        result.status,
        result.configuration_id,
        result.version,
        result.index_name,
    )
    return 0


async def _sync_with_client(
    settings: Settings,
    client: DjangoClient,
    configuration_id: str,
    authorization: str,
) -> RuleSyncResult:
    user = await read_current_user(client, authorization)
    cache = RuleRuntimeCache(settings)
    service = ApprovedRuleSyncService(DjangoApprovedRuleReader(client), cache)
    try:
        return await service.sync(
            audit_user_id(user),
            configuration_id,
            authorization,
            f"cli-{uuid4()}",
        )
    finally:
        await cache.aclose()


def _django_client(settings: Settings) -> DjangoClient:
    return DjangoClient(
        str(settings.django_api_base_url),
        timeout_seconds=settings.django_timeout_seconds,
        max_response_bytes=settings.django_max_response_bytes,
        host_header=settings.django_api_host_header,
    )


if __name__ == "__main__":
    sys.exit(main())
