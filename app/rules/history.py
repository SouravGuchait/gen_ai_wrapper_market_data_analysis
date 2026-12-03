from collections.abc import Mapping
from dataclasses import dataclass
from http import HTTPStatus
from typing import Annotated, ClassVar

import httpx
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue, ValidationError

from app.clients.django import DjangoAPIError, DjangoClient
from app.rules.allowlist import DjangoRuleSchema, SchemaAllowlist
from app.rules.exceptions import (
    RuleAuthRejected,
    RuleError,
    RuleNotFound,
    RuleUpstreamInvalid,
    RuleUpstreamUnavailable,
)
from app.rules.payload import compile_approved_config
from app.rules.schemas import CompiledConfig

_DRAFT_ASSET_TYPES = frozenset({"ohlcv", "tick"})


def _empty_compiled_config(value: object) -> object:
    if value is None:
        return {}
    return value


class HistoryVersion(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    version: int = 0
    description: str = ""
    status: str = ""
    compiled_config: Annotated[JsonValue, BeforeValidator(_empty_compiled_config)] = Field(
        default_factory=dict
    )


class HistoryConfiguration(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    id: str
    asset_type: str = ""
    current_version: HistoryVersion
    versions: list[HistoryVersion] = Field(default_factory=list)


class DjangoHistoryEnvelope(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    data: HistoryConfiguration


class DjangoSchemaEnvelope(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    data: DjangoRuleSchema


@dataclass(frozen=True)
class ApprovedSnapshot:
    version: int
    description: str
    compiled: CompiledConfig


@dataclass(frozen=True)
class ConfigurationDraft:
    configuration_id: str
    asset_type: str
    version: int
    description: str
    approved: tuple[ApprovedSnapshot, ...]


class DjangoRuleHistory:
    """Read one owned configuration and the schema allowlist. It does not mutate Django."""

    def __init__(self, client: DjangoClient) -> None:
        self._client = client

    async def read(self, configuration_id: str, authorization: str) -> ConfigurationDraft:
        response = await self._get(f"api/v1/rules/{configuration_id}/", authorization, {})
        return _draft(response.content, configuration_id)

    async def schema(self, asset_type: str, authorization: str) -> SchemaAllowlist:
        response = await self._get(
            "api/v1/rules/schema/",
            authorization,
            {"asset_type": asset_type},
        )
        return _allowlist(response.content, asset_type)

    async def _get(
        self,
        path: str,
        authorization: str,
        params: Mapping[str, str],
    ) -> httpx.Response:
        try:
            response = await self._client.read(
                path,
                headers={"Authorization": authorization},
                params=params,
            )
        except DjangoAPIError as exc:
            raise _transport(exc) from exc
        error = _status(response.status_code)
        if error is not None:
            raise error
        return response


def _draft(content: bytes, configuration_id: str) -> ConfigurationDraft:
    try:
        envelope = DjangoHistoryEnvelope.model_validate_json(content)
    except ValidationError as exc:
        raise RuleUpstreamInvalid("Validation rules returned an invalid response") from exc
    data = envelope.data
    if data.id != configuration_id or data.asset_type not in _DRAFT_ASSET_TYPES:
        raise RuleUpstreamInvalid("Validation rules returned an invalid response")
    current = data.current_version
    return ConfigurationDraft(
        configuration_id=data.id,
        asset_type=data.asset_type,
        version=current.version,
        description=current.description,
        approved=_snapshots(data),
    )


def _allowlist(content: bytes, asset_type: str) -> SchemaAllowlist:
    try:
        envelope = DjangoSchemaEnvelope.model_validate_json(content)
    except ValidationError as exc:
        raise RuleUpstreamInvalid("Validation rules returned an invalid response") from exc
    schema = envelope.data
    if schema.asset_type != asset_type or schema.schema_version < 1:
        raise RuleUpstreamInvalid("Validation rules returned an invalid response")
    if len(schema.columns) == 0 or len(schema.operators) == 0:
        raise RuleUpstreamInvalid("Validation rules returned an invalid response")
    return SchemaAllowlist(schema)


def _snapshots(data: HistoryConfiguration) -> tuple[ApprovedSnapshot, ...]:
    seen: set[int] = set()
    found: list[ApprovedSnapshot] = []
    for version in (data.current_version, *data.versions):
        if version.version in seen:
            continue
        seen.add(version.version)
        snapshot = _snapshot(version, data.asset_type)
        if snapshot is not None:
            found.append(snapshot)
    return tuple(found)


def _snapshot(version: HistoryVersion, asset_type: str) -> ApprovedSnapshot | None:
    compiled = _approved_config(version, asset_type)
    if compiled is None:
        return None
    return ApprovedSnapshot(version.version, version.description, compiled)


def _approved_config(version: HistoryVersion, asset_type: str) -> CompiledConfig | None:
    if version.status != "approved":
        return None
    compiled = _compile_or_none(version.compiled_config, asset_type)
    if compiled is None or len(compiled.rules) == 0:
        return None
    return compiled


def _compile_or_none(raw: object, asset_type: str) -> CompiledConfig | None:
    try:
        return compile_approved_config(raw, asset_type)
    except RuleError:
        return None


def _status(status_code: int) -> RuleError | None:
    if status_code == HTTPStatus.OK:
        return None
    if status_code == HTTPStatus.NOT_FOUND:
        return RuleNotFound("Validation configuration was not found")
    return _upstream(status_code)


def _upstream(status_code: int) -> RuleError:
    if status_code in {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN}:
        return RuleAuthRejected("Invalid or expired access token")
    if (
        status_code == HTTPStatus.TOO_MANY_REQUESTS
        or status_code >= HTTPStatus.INTERNAL_SERVER_ERROR
    ):
        return RuleUpstreamUnavailable("Validation rules are unavailable")
    return RuleUpstreamInvalid("Validation rules returned an invalid response")


def _transport(exc: DjangoAPIError) -> RuleError:
    if exc.status_code == 0 or exc.status_code >= HTTPStatus.INTERNAL_SERVER_ERROR:
        return RuleUpstreamUnavailable("Validation rules are unavailable")
    if exc.status_code == HTTPStatus.NOT_FOUND:
        return RuleNotFound("Validation configuration was not found")
    return RuleUpstreamInvalid("Validation rules returned an invalid response")
