from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ApprovalStatus = Literal["pending", "approved", "rejected", "expired", "executed", "failed"]
QueryStatus = Literal["ok", "timeout", "unavailable", "rejected", "failed"]


class ApprovedColumn(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z_][a-z0-9_]{0,63}$")
    type: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=300)


class ApprovedView(BaseModel):
    """One reporting view the LLM is allowed to see. User-owned Django tables stay off this list."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z_][a-z0-9_]{0,63}\.[a-z_][a-z0-9_]{0,63}$")
    ownership: Literal["shared", "user"]
    user_column: str = ""
    description: str = Field(min_length=1, max_length=300)
    columns: list[ApprovedColumn] = Field(min_length=1)

    @model_validator(mode="after")
    def owner_column_matches_scope(self) -> "ApprovedView":
        if self.ownership == "user" and self.user_column == "":
            raise ValueError("A user-scoped view needs an owner column")
        if self.ownership == "shared" and self.user_column != "":
            raise ValueError("A shared view cannot name an owner column")
        if self.user_column != "" and not any(
            column.name == self.user_column for column in self.columns
        ):
            raise ValueError("The owner column must be in the approved column list")
        return self


class SqlDraft(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    sql: str = Field(min_length=1, max_length=8000)
    parameters: dict[str, str] = Field(default_factory=dict)
    django_gap: str = Field(min_length=1, max_length=500)


class ValidationResult(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    accepted: bool
    code: str
    reason: str
    views: list[str]
    scope: str
    normalized_sql: str


class QueryPage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    status: QueryStatus
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, str | None]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    byte_limited: bool = False
    duration_ms: int = 0
    reason: str = ""

    @property
    def limited(self) -> bool:
        return self.truncated or self.byte_limited


class ApprovalRecord(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    approval_id: str
    request_id: str
    user_id: str
    question: str
    sql: str
    parameters: dict[str, str]
    database: str
    views: list[str]
    scope: str
    row_limit: int
    django_gap: str
    payload_hash: str
    status: ApprovalStatus
    created_at: str
    expires_at: str
    decision_comment: str = ""
    row_count: int = 0
    duration_ms: int = 0
    limited: bool = False


class MysqlApprovalSummary(BaseModel):
    """Fields the user must see before a fallback query runs."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    approval_id: str
    question: str
    sql: str
    parameters: dict[str, str]
    database: str
    views: list[str]
    scope: str
    row_limit: int
    django_gap: str
    status: ApprovalStatus
    expires_at: str
    source: Literal["mysql_mcp_fallback"] = "mysql_mcp_fallback"


class MysqlExecutionResult(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    approval_id: str
    answer: str
    columns: list[str]
    rows: list[dict[str, str | None]]
    row_count: int
    limited: bool
    duration_ms: int
    source: Literal["mysql_mcp_fallback"] = "mysql_mcp_fallback"


class ApprovalDecision(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    comment: str = Field(default="", max_length=500)


class MysqlEnvelope(BaseModel):
    success: bool
    data: MysqlApprovalSummary | MysqlExecutionResult | None = None
    errors: list[str] | None = None
