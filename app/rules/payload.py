import re
from datetime import UTC, datetime

from pydantic import ValidationError

from app.rules.exceptions import RulePayloadRejected, RuleUpstreamInvalid
from app.rules.schemas import (
    ASSET_TYPES,
    RECORD_TYPE,
    CompiledConfig,
    OwnedRule,
    PreparedRule,
    RuleMetadata,
)

_FORBIDDEN_KEYS = frozenset(
    {
        "trades",
        "rows",
        "candles",
        "prices",
        "ohlcv",
        "file",
        "csv",
        "file_bytes",
        "authorization",
        "jwt",
        "access_token",
        "refresh_token",
        "api_key",
        "password",
        "bearer",
        "secret",
    }
)
_SECRET_TEXT = re.compile(
    r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r"|(?i:\bbearer\s+[A-Za-z0-9._-]{8,})"
    r"|(?i:\b(?:api[_-]?key|secret|password)\b\s*[:=]\s*\S+)"
)
_METADATA_KEYS = frozenset(
    {
        "record_type",
        "user_id",
        "configuration_id",
        "version",
        "asset_type",
        "description",
        "compiled_config_json",
        "updated_at",
    }
)
_MAX_COMPILED_JSON = 30_000


def compile_approved_config(raw: object, asset_type: str) -> CompiledConfig:
    if asset_type not in ASSET_TYPES:
        raise RuleUpstreamInvalid("Validation rules returned an invalid response")
    if raw is None:
        return CompiledConfig()
    reject_forbidden_keys(raw)
    compiled = _strict_config(raw)
    if len(compiled.rules) == 0:
        return CompiledConfig()
    if compiled.asset_type != asset_type or compiled.schema_version < 1:
        raise RulePayloadRejected("Rule payload contains forbidden fields")
    reject_secret_text(compiled.model_dump_json(exclude_defaults=True))
    return compiled


def prepare_rule(rule: OwnedRule, user_id: str) -> PreparedRule:
    if rule.status != "approved" or len(rule.rules) == 0:
        raise RulePayloadRejected("Rule payload contains forbidden fields")
    compiled = CompiledConfig(
        schema_version=rule.schema_version,
        asset_type=rule.asset_type,
        rules=list(rule.rules),
    )
    description = normalize_description(rule.description)
    reject_secret_text(description)
    embedding_text = _embedding_text(description, compiled)
    reject_secret_text(embedding_text)
    metadata = RuleMetadata(
        record_type=RECORD_TYPE,
        user_id=user_id,
        configuration_id=rule.configuration_id,
        version=rule.version,
        asset_type=rule.asset_type,
        description=description,
        compiled_config_json=compiled.model_dump_json(exclude_defaults=True),
        updated_at=_utc_now(),
    )
    assert_metadata_safe(metadata)
    return PreparedRule(
        vector_id=rule_vector_id(user_id, rule.configuration_id),
        embedding_text=embedding_text,
        metadata=metadata,
    )


def normalize_description(text: str) -> str:
    return " ".join(text.split())


def rule_vector_id(user_id: str, configuration_id: str) -> str:
    return f"rule:{user_id}:{configuration_id}"


def metadata_values(metadata: RuleMetadata) -> dict[str, str | int]:
    values: dict[str, str | int] = {
        "record_type": metadata.record_type,
        "user_id": metadata.user_id,
        "configuration_id": metadata.configuration_id,
        "version": metadata.version,
        "asset_type": metadata.asset_type,
        "description": metadata.description,
        "compiled_config_json": metadata.compiled_config_json,
        "updated_at": metadata.updated_at,
    }
    return values


def assert_metadata_safe(metadata: RuleMetadata) -> None:
    values = metadata_values(metadata)
    if frozenset(values) != _METADATA_KEYS:
        raise RulePayloadRejected("Rule payload contains forbidden fields")
    if metadata.record_type != RECORD_TYPE:
        raise RulePayloadRejected("Rule payload contains forbidden fields")
    if len(metadata.compiled_config_json) > _MAX_COMPILED_JSON:
        raise RulePayloadRejected("Rule payload contains forbidden fields")
    for key in values:
        reject_secret_text(key)
    reject_secret_text(metadata.description)
    reject_secret_text(metadata.compiled_config_json)
    reject_secret_text(metadata.user_id)
    reject_secret_text(metadata.configuration_id)


def reject_secret_text(text: str) -> None:
    if _SECRET_TEXT.search(text) is not None:
        raise RulePayloadRejected("Rule payload contains forbidden fields")


def reject_forbidden_keys(value: object) -> None:
    if isinstance(value, dict):
        _reject_mapping(value)
        return
    if isinstance(value, list):
        for item in value:
            reject_forbidden_keys(item)


def _reject_mapping(value: dict[object, object]) -> None:
    for key, item in value.items():
        if isinstance(key, str) and key.lower() in _FORBIDDEN_KEYS:
            raise RulePayloadRejected("Rule payload contains forbidden fields")
        reject_forbidden_keys(item)


def _strict_config(raw: object) -> CompiledConfig:
    try:
        return CompiledConfig.model_validate(raw)
    except ValidationError as exc:
        raise RulePayloadRejected("Rule payload contains forbidden fields") from exc


def _embedding_text(description: str, compiled: CompiledConfig) -> str:
    lines = [description]
    for rule in compiled.rules:
        lines.append(f"{rule.column} {rule.operator} {rule.message}")
    return "\n".join(line for line in lines if line != "")


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
