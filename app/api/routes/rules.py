from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPBearer

from app.api.dependencies import (
    get_approved_rule_sync,
    get_current_django_user,
    get_rule_interpreter,
)
from app.core.request_id import read_request_id
from app.rules.allowlist import publish_config
from app.rules.interpreter import InterpretCall, RuleInterpreterService
from app.rules.service import ApprovedRuleSyncService
from app.schemas.django_user import DjangoAuthMe
from app.schemas.rules import RuleContextResponse, RuleInterpretResponse
from app.services.llm_service import audit_user_id

_bearer_scheme = HTTPBearer(auto_error=False)
router = APIRouter(
    prefix="/rules",
    tags=["rules"],
    dependencies=[Depends(_bearer_scheme)],
)


@router.post("/{configuration_id}/context/", response_model=RuleContextResponse)
async def sync_approved_rule_context(
    configuration_id: UUID,
    request: Request,
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
    service: Annotated[ApprovedRuleSyncService, Depends(get_approved_rule_sync)],
) -> RuleContextResponse:
    result = await service.sync(
        audit_user_id(user),
        str(configuration_id),
        request.headers.get("authorization", ""),
        read_request_id(request),
    )
    return RuleContextResponse(
        configuration_id=result.configuration_id,
        version=result.version,
        asset_type=result.asset_type,
        index_name=result.index_name,
        status=result.status,
    )


@router.post(
    "/{configuration_id}/interpret/",
    response_model=RuleInterpretResponse,
    response_model_exclude_unset=True,
)
async def interpret_validation_rule(
    configuration_id: UUID,
    request: Request,
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
    service: Annotated[RuleInterpreterService, Depends(get_rule_interpreter)],
) -> RuleInterpretResponse:
    result = await service.interpret(
        InterpretCall(
            audit_user_id(user),
            str(configuration_id),
            request.headers.get("authorization", ""),
            read_request_id(request),
        )
    )
    compiled = None
    if result.include_config:
        compiled = publish_config(result.compiled_config)
    return RuleInterpretResponse(
        configuration_id=result.configuration_id,
        asset_type=result.asset_type,
        version=result.version,
        status=result.status,
        is_new_rule=result.is_new_rule,
        resolution_source=result.resolution_source,
        prompt_message=result.prompt_message,
        compiled_config=compiled,
        issues=list(result.issues),
    )
