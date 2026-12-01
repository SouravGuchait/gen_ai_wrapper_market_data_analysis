from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPBearer

from app.api.dependencies import get_approved_rule_sync, get_current_django_user
from app.core.request_id import read_request_id
from app.rules.service import ApprovedRuleSyncService
from app.schemas.django_user import DjangoAuthMe
from app.schemas.rules import RuleContextResponse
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
