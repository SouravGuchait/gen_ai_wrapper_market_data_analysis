from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.mysql import MysqlApprovalSummary


class AnalyticsSource(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    type: Literal["django_api", "documentation"]
    name: str


class AnalyticsSeries(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    metric: str = ""
    instrument_symbol: str = ""
    instrument_name: str = ""
    instrument_id: int = 0
    exchange_code: str = ""
    portfolio_id: str = ""
    portfolio_name: str = ""
    timeframe: str = ""
    window: int = 0
    return_type: str = ""
    results: list[dict[str, object]] = Field(default_factory=list)
    maximum_drawdown: float = 0.0


class AnalyticsData(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    metric: str = ""
    instrument_symbol: str = ""
    instrument_name: str = ""
    instrument_id: int = 0
    exchange_code: str = ""
    portfolio_id: str = ""
    portfolio_name: str = ""
    timeframe: str = ""
    window: int = 0
    return_type: str = ""
    results: list[dict[str, object]] = Field(default_factory=list)
    series: list[AnalyticsSeries] = Field(default_factory=list)
    maximum_drawdown: float = 0.0


class AnalyticsAnswer(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    conversation_id: str = ""
    answer: str
    intent: Literal["conceptual", "analytics", "comparison", "unsupported"]
    data: AnalyticsData
    sources: list[AnalyticsSource] = Field(default_factory=list)
    status: Literal[
        "completed",
        "clarification_required",
        "unsupported",
        "failed",
        "approval_required",
    ]
    mysql_approval: MysqlApprovalSummary | None = None


class AnalyticsEnvelope(BaseModel):
    success: bool
    data: AnalyticsAnswer | None = None
    errors: list[str] | None = None
