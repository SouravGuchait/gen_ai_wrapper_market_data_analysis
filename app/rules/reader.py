from http import HTTPStatus
from typing import Annotated, ClassVar

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue, ValidationError

from app.clients.django import DjangoAPIError, DjangoClient
from app.rules.exceptions import (
    RuleAuthRejected,
    RuleError,
    RuleNotFound,
    RuleUpstreamInvalid,
    RuleUpstreamUnavailable,
)
from app.rules.payload import compile_approved_config
from app.rules.schemas import CompiledRuleItem, OwnedRule
from app.schemas.django_user import DjangoAuthMe
from app.services.llm_service import audit_user_id


def _empty_compiled_config(value: object) -> object:
    if value is None:
        return {}
    return value


class DjangoRuleVersion(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    version: int = 0
    description: str = ""
    status: str = ""
    compiled_config: Annotated[JsonValue, BeforeValidator(_empty_compiled_config)] = Field(
        default_factory=dict
    )


class DjangoRuleConfiguration(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    id: str
    asset_type: str = ""
    current_version: DjangoRuleVersion


class DjangoRuleEnvelope(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    data: DjangoRuleConfiguration


class DjangoApprovedRuleReader:
    """Read one owned validation configuration from Django."""

    def __init__(self, client: DjangoClient) -> None:
        self._client = client

    async def read(self, configuration_id: str, authorization: str) -> OwnedRule:
        try:
            response = await self._client.read(
                f"api/v1/rules/{configuration_id}/",
                headers={"Authorization": authorization},
            )
        except DjangoAPIError as exc:
            raise _transport_error(exc) from exc
        status_error = _status_error(response.status_code)
        if status_error is not None:
            raise status_error
        return _owned_rule(response.content, configuration_id)


async def read_current_user(client: DjangoClient, authorization: str) -> DjangoAuthMe:
    try:
        response = await client.request(
            "GET",
            "api/v1/auth/me/",
            headers={"Authorization": authorization},
        )
    except DjangoAPIError as exc:
        raise _auth_transport(exc) from exc
    try:
        user = DjangoAuthMe.model_validate_json(response.content)
    except ValidationError as exc:
        raise RuleUpstreamInvalid("Authentication service returned an invalid response") from exc
    if audit_user_id(user) == "unknown":
        raise RuleUpstreamInvalid("Authentication service returned an invalid response")
    return user


def _owned_rule(content: bytes, configuration_id: str) -> OwnedRule:
    try:
        envelope = DjangoRuleEnvelope.model_validate_json(content)
    except ValidationError as exc:
        raise RuleUpstreamInvalid("Validation rules returned an invalid response") from exc
    data = envelope.data
    if data.id != configuration_id:
        raise RuleUpstreamInvalid("Validation rules returned an invalid response")
    version = data.current_version
    schema_version = 0
    rules: tuple[CompiledRuleItem, ...] = ()
    if version.status == "approved":
        compiled = compile_approved_config(version.compiled_config, data.asset_type)
        schema_version = compiled.schema_version
        rules = tuple(compiled.rules)
    return OwnedRule(
        configuration_id=data.id,
        asset_type=data.asset_type,
        version=version.version,
        status=version.status,
        description=version.description,
        schema_version=schema_version,
        rules=rules,
    )


def _status_error(status_code: int) -> RuleError | None:
    if status_code == HTTPStatus.OK:
        return None
    if status_code == HTTPStatus.NOT_FOUND:
        return RuleNotFound("Validation configuration was not found")
    return _upstream_status(status_code)


def _upstream_status(status_code: int) -> RuleError:
    if status_code in {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN}:
        return RuleAuthRejected("Invalid or expired access token")
    if (
        status_code == HTTPStatus.TOO_MANY_REQUESTS
        or status_code >= HTTPStatus.INTERNAL_SERVER_ERROR
    ):
        return RuleUpstreamUnavailable("Validation rules are unavailable")
    return RuleUpstreamInvalid("Validation rules returned an invalid response")


def _transport_error(exc: DjangoAPIError) -> RuleError:
    if exc.status_code == 0 or exc.status_code >= HTTPStatus.INTERNAL_SERVER_ERROR:
        return RuleUpstreamUnavailable("Validation rules are unavailable")
    if exc.status_code == HTTPStatus.NOT_FOUND:
        return RuleNotFound("Validation configuration was not found")
    return RuleUpstreamInvalid("Validation rules returned an invalid response")


def _auth_transport(exc: DjangoAPIError) -> RuleError:
    if exc.status_code in {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN}:
        return RuleAuthRejected("Invalid or expired access token")
    if exc.status_code == 0 or exc.status_code >= HTTPStatus.INTERNAL_SERVER_ERROR:
        return RuleUpstreamUnavailable("Authentication service unavailable")
    return RuleUpstreamInvalid("Unable to verify credentials")
