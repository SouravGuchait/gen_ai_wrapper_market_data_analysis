from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPBearer

from app.api.dependencies import get_current_django_user
from app.core.request_id import read_request_id
from app.mcp.exceptions import MysqlMcpUnavailable
from app.mcp.factory import open_mysql_fallback
from app.mcp.service import MysqlFallbackService
from app.schemas.django_user import DjangoAuthMe
from app.schemas.mysql import ApprovalDecision, MysqlEnvelope
from app.services.llm_service import audit_user_id

_bearer_scheme = HTTPBearer(auto_error=False)
router = APIRouter(
    prefix="/mysql",
    tags=["mysql"],
    dependencies=[Depends(_bearer_scheme)],
)


@router.get("/approvals/{approval_id}", response_model=MysqlEnvelope)
async def read_approval(
    approval_id: str,
    request: Request,
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
) -> MysqlEnvelope:
    summary = await _service(request).get(approval_id, audit_user_id(user))
    return MysqlEnvelope(success=True, data=summary)


@router.post("/approvals/{approval_id}/approve", response_model=MysqlEnvelope)
async def approve_query(
    approval_id: str,
    payload: ApprovalDecision,
    request: Request,
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
) -> MysqlEnvelope:
    result = await _service(request).approve(
        approval_id,
        audit_user_id(user),
        payload.comment,
        read_request_id(request),
    )
    return MysqlEnvelope(success=True, data=result)


@router.post("/approvals/{approval_id}/reject", response_model=MysqlEnvelope)
async def reject_query(
    approval_id: str,
    payload: ApprovalDecision,
    request: Request,
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
) -> MysqlEnvelope:
    summary = await _service(request).reject(
        approval_id,
        audit_user_id(user),
        payload.comment,
        read_request_id(request),
    )
    return MysqlEnvelope(success=True, data=summary)


def _service(request: Request) -> MysqlFallbackService:
    service = open_mysql_fallback(request)
    if service is None:
        raise MysqlMcpUnavailable("unavailable", "The MySQL MCP server is unavailable.")
    return service
