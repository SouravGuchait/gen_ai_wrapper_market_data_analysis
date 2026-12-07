import asyncio
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from app.llm.base import LLMProvider
from app.llm.exceptions import LocalRateLimitError
from app.llm.rate_limit import RateLimiter
from app.mcp.audit import AuditEvent, write_audit
from app.mcp.catalog import SchemaCatalog
from app.mcp.exceptions import (
    MysqlApprovalConflict,
    MysqlApprovalExpired,
    MysqlApprovalNotFound,
    MysqlFallbackError,
    MysqlPolicyError,
)
from app.mcp.gateway import ordered_params
from app.mcp.hashing import payload_hash, query_hash
from app.mcp.limits import redact_row
from app.mcp.ports import FallbackRequest, MysqlQueryClient
from app.mcp.store import ApprovalStore, Decision
from app.mcp.validator import SqlPolicy
from app.prompts.mysql_fallback import MYSQL_SQL_DRAFT
from app.prompts.registry import render_prompt
from app.schemas.analytics import AnalyticsAnswer, AnalyticsData
from app.schemas.mysql import (
    ApprovalRecord,
    MysqlApprovalSummary,
    MysqlExecutionResult,
    QueryPage,
    SqlDraft,
    ValidationResult,
)

_OWNER_PARAMETER = "requester_user_id"
_NO_SCHEMA = (
    "MySQL fallback is enabled, but no approved reporting views are configured. "
    "User-owned tables stay closed until a read-only view enforces the same owner filter as Django."
)
_PENDING = (
    "Django analytics cannot answer this request. "
    "Review the exact SQL and approve it before it runs."
)
_FALLBACK = (
    "This result came from an approved MySQL MCP fallback query, not the Django analytics API."
)


@dataclass
class MysqlRuntime:
    compiler: LLMProvider
    limiter: RateLimiter
    catalog: SchemaCatalog
    policy: SqlPolicy
    store: ApprovalStore
    client: MysqlQueryClient
    clock: Callable[[], datetime]
    database: str
    ttl_seconds: int
    row_limit: int


def redact_fallback_inputs(inputs: dict[str, object]) -> dict[str, str]:
    request = inputs.get("request")
    if isinstance(request, FallbackRequest):
        return {"request_id": request.request_id, "user_id": request.user_id}
    return _ids(inputs)


def redact_fallback_output(result: object) -> dict[str, str]:
    if isinstance(result, AnalyticsAnswer):
        return {"status": result.status, "intent": result.intent}
    if isinstance(result, MysqlExecutionResult):
        return {"approval_id": result.approval_id, "source": result.source}
    return {"status": "redacted"}


class MysqlFallbackService:
    """Django stays first. MySQL runs only after the user approves the exact SQL."""

    def __init__(self, runtime: MysqlRuntime) -> None:
        self._runtime = runtime

    @traceable(
        name="mysql_mcp_propose",
        run_type="chain",
        process_inputs=redact_fallback_inputs,
        process_outputs=redact_fallback_output,
    )
    async def propose(self, request: FallbackRequest) -> AnalyticsAnswer:
        if len(self._runtime.catalog.views) == 0:
            _audit_request(request, "", "schema_unavailable", "disabled")
            return _answer(request, "unsupported", _NO_SCHEMA, None)
        draft = await self._draft(request)
        parameters = bind_parameters(draft.sql, draft.parameters, request.user_id)
        verdict = self._runtime.policy.validate(draft.sql, parameters, request.user_id)
        if not verdict.accepted:
            _audit_request(request, query_hash(draft.sql), verdict.code, "rejected_sql")
            return _answer(request, "failed", verdict.reason, None)
        record = _new_record(request, draft, parameters, verdict, self._runtime)
        await asyncio.to_thread(self._runtime.store.create, record)
        _audit_record(record, "pending", "approval_created", 0, 0)
        remember_mysql(request.request_id, request.user_id, record.approval_id)
        text = f"{_PENDING} Approval {record.approval_id} expires at {record.expires_at}."
        return _answer(request, "approval_required", text, summary(record))

    @traceable(
        name="mysql_mcp_approve",
        run_type="chain",
        process_inputs=redact_fallback_inputs,
        process_outputs=redact_fallback_output,
    )
    async def approve(
        self,
        approval_id: str,
        user_id: str,
        comment: str,
        request_id: str,
    ) -> MysqlExecutionResult:
        record = await self._load(approval_id, user_id)
        await self._ensure_pending(record)
        await self._recheck(record, user_id)
        claimed = await self._decide(record, "pending", "approved", "")
        if not claimed:
            raise MysqlApprovalConflict("duplicate", "The approval request was already decided.")
        page = await self._run(record)
        return await self._complete(record, page, comment, request_id)

    async def reject(
        self,
        approval_id: str,
        user_id: str,
        comment: str,
        request_id: str,
    ) -> MysqlApprovalSummary:
        record = await self._load(approval_id, user_id)
        await self._ensure_pending(record)
        saved = await self._decide(record, "pending", "rejected", comment)
        if not saved:
            raise MysqlApprovalConflict("duplicate", "The approval request was already decided.")
        _audit_record(record, "rejected", "approval_rejected", 0, 0)
        remember_mysql(request_id, user_id, approval_id)
        rejected = record.model_copy(update={"status": "rejected", "decision_comment": comment})
        return summary(rejected)

    async def get(self, approval_id: str, user_id: str) -> MysqlApprovalSummary:
        return summary(await self._load(approval_id, user_id))

    async def _draft(self, request: FallbackRequest) -> SqlDraft:
        if not self._runtime.limiter.allow(request.user_id, time.monotonic()):
            raise LocalRateLimitError("Too many LLM requests")
        rendered = render_prompt(
            MYSQL_SQL_DRAFT,
            {"schema": self._runtime.catalog.prompt_text(), "message": request.message},
        )
        return await self._runtime.compiler.generate_structured(
            system_message=rendered.system_message,
            user_message=rendered.user_message,
            config=request.config,
            schema=SqlDraft,
        )

    async def _load(self, approval_id: str, user_id: str) -> ApprovalRecord:
        record = await asyncio.to_thread(self._runtime.store.get_owned, approval_id, user_id)
        if record is None:
            raise MysqlApprovalNotFound("missing", "Approval request not found.")
        return record

    async def _ensure_pending(self, record: ApprovalRecord) -> None:
        if _expired(record, self._runtime.clock()):
            await self._decide(record, "pending", "expired", "")
            raise MysqlApprovalExpired("expired", "The approval request has expired.")
        if record.status != "pending":
            raise MysqlApprovalConflict("duplicate", "The approval request was already decided.")

    async def _recheck(self, record: ApprovalRecord, user_id: str) -> None:
        verdict = self._runtime.policy.validate(record.sql, record.parameters, user_id)
        digest = payload_hash(
            record.sql,
            record.parameters,
            record.database,
            record.views,
            record.row_limit,
        )
        if verdict.accepted and digest == record.payload_hash:
            return
        await self._decide(record, "pending", "failed", "")
        if digest != record.payload_hash:
            raise MysqlPolicyError(
                "payload_changed",
                "The approved query no longer matches the stored approval.",
            )
        raise MysqlPolicyError(verdict.code, verdict.reason)

    async def _run(self, record: ApprovalRecord) -> QueryPage:
        try:
            params = ordered_params(record.sql, record.parameters)
            page = await self._runtime.client.mysql_query(record.sql, params)
        except MysqlFallbackError:
            await self._decide(record, "approved", "failed", "")
            _audit_record(record, "failed", "execution_failed", 0, 0)
            raise
        return _safe_page(page)

    async def _complete(
        self,
        record: ApprovalRecord,
        page: QueryPage,
        comment: str,
        request_id: str,
    ) -> MysqlExecutionResult:
        updated = record.model_copy(
            update={
                "status": "executed",
                "decision_comment": comment,
                "row_count": page.row_count,
                "duration_ms": page.duration_ms,
                "limited": page.limited,
            }
        )
        saved = await asyncio.to_thread(self._runtime.store.finish, updated)
        if not saved:
            raise MysqlApprovalConflict("duplicate", "The approval request was already decided.")
        _audit_record(updated, "approved", "executed", page.duration_ms, page.row_count)
        remember_mysql(request_id, record.user_id, record.approval_id)
        return MysqlExecutionResult(
            approval_id=record.approval_id,
            answer=_label(page),
            columns=page.columns,
            rows=page.rows,
            row_count=page.row_count,
            limited=page.limited,
            duration_ms=page.duration_ms,
        )

    async def _decide(
        self,
        record: ApprovalRecord,
        expected: Literal["pending", "approved"],
        status: Literal["approved", "rejected", "expired", "failed"],
        comment: str,
    ) -> bool:
        decision = Decision(record.approval_id, record.user_id, expected, status, comment)
        return await asyncio.to_thread(self._runtime.store.decide, decision)


def bind_parameters(sql: str, supplied: dict[str, str], user_id: str) -> dict[str, str]:
    parameters = {key: value for key, value in supplied.items() if key != _OWNER_PARAMETER}
    if f":{_OWNER_PARAMETER}" in sql:
        parameters[_OWNER_PARAMETER] = user_id
    return parameters


def summary(record: ApprovalRecord) -> MysqlApprovalSummary:
    return MysqlApprovalSummary(
        approval_id=record.approval_id,
        question=record.question,
        sql=record.sql,
        parameters=record.parameters,
        database=record.database,
        views=record.views,
        scope=record.scope,
        row_limit=record.row_limit,
        django_gap=record.django_gap,
        status=record.status,
        expires_at=record.expires_at,
    )


def remember_mysql(request_id: str, user_id: str, approval_id: str) -> None:
    run_tree = get_current_run_tree()
    if run_tree is None:
        return
    run_tree.metadata["request_id"] = request_id
    run_tree.metadata["user_id"] = user_id
    run_tree.metadata["approval_id"] = approval_id
    run_tree.metadata["graph"] = "mysql_mcp"


def utc_now() -> datetime:
    return datetime.now(UTC)


def _new_record(
    request: FallbackRequest,
    draft: SqlDraft,
    parameters: dict[str, str],
    verdict: ValidationResult,
    runtime: MysqlRuntime,
) -> ApprovalRecord:
    created = runtime.clock()
    expires = created + timedelta(seconds=runtime.ttl_seconds)
    return ApprovalRecord(
        approval_id=uuid.uuid4().hex,
        request_id=request.request_id,
        user_id=request.user_id,
        question=request.message,
        sql=verdict.normalized_sql,
        parameters=parameters,
        database=runtime.database,
        views=verdict.views,
        scope=verdict.scope,
        row_limit=runtime.row_limit,
        django_gap=draft.django_gap,
        payload_hash=payload_hash(
            verdict.normalized_sql,
            parameters,
            runtime.database,
            verdict.views,
            runtime.row_limit,
        ),
        status="pending",
        created_at=_iso(created),
        expires_at=_iso(expires),
    )


def _answer(
    request: FallbackRequest,
    status: Literal["approval_required", "unsupported", "failed"],
    text: str,
    approval: MysqlApprovalSummary | None,
) -> AnalyticsAnswer:
    intent: Literal["analytics", "unsupported"] = "unsupported"
    if status == "approval_required":
        intent = "analytics"
    return AnalyticsAnswer(
        conversation_id=request.conversation_id,
        answer=text,
        intent=intent,
        data=AnalyticsData(),
        sources=[],
        status=status,
        mysql_approval=approval,
    )


def _audit_request(request: FallbackRequest, digest: str, decision: str, status: str) -> None:
    write_audit(
        AuditEvent(
            request_id=request.request_id,
            approval_id="",
            user_id=request.user_id,
            query_hash=digest,
            approved_sql_hash="",
            views="",
            decision=decision,
            duration_ms=0,
            row_count=0,
            status=status,
        )
    )


def _audit_record(
    record: ApprovalRecord,
    decision: str,
    status: str,
    duration_ms: int,
    row_count: int,
) -> None:
    write_audit(
        AuditEvent(
            request_id=record.request_id,
            approval_id=record.approval_id,
            user_id=record.user_id,
            query_hash=query_hash(record.sql),
            approved_sql_hash=record.payload_hash,
            views=",".join(record.views),
            decision=decision,
            duration_ms=duration_ms,
            row_count=row_count,
            status=status,
        )
    )


def _label(page: QueryPage) -> str:
    if page.row_count == 0:
        return f"{_FALLBACK} The query returned no rows."
    if page.limited:
        return f"{_FALLBACK} The returned rows were limited and are not the complete dataset."
    return _FALLBACK


def _expired(record: ApprovalRecord, now: datetime) -> bool:
    return now >= datetime.fromisoformat(record.expires_at)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="seconds")


def _ids(inputs: dict[str, object]) -> dict[str, str]:
    kept: dict[str, str] = {}
    for key in ("request_id", "user_id", "approval_id"):
        value = inputs.get(key)
        if isinstance(value, str):
            kept[key] = value
    if len(kept) == 0:
        return {"request": "redacted"}
    return kept


def _safe_page(page: QueryPage) -> QueryPage:
    return page.model_copy(update={"rows": [redact_row(row) for row in page.rows]})
