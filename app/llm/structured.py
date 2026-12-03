from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field


class ValidationRule(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    field: str = Field(min_length=1, max_length=128)
    operator: Literal[
        "greater_than",
        "greater_than_or_equal",
        "less_than",
        "less_than_or_equal",
        "equal",
    ]
    value: float
    action: Literal["reject_record", "flag_record"]


class RuleDraft(BaseModel):
    """Validated rule interpretation. This model does not approve or execute rules."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    status: Literal["draft"]
    rules: list[ValidationRule]
    clarification_required: bool
    clarification_questions: list[str]


class IntentClassification(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    intent: Literal["conceptual", "analytics", "comparison", "unsupported"]
    reason: str = Field(min_length=1, max_length=500)


class AssistanceIntent(BaseModel):
    """Intent label for the assistance graph. It does not select a tool."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    intent: Literal[
        "analytics",
        "comparison",
        "conceptual",
        "general_technical",
        "documentation",
        "architecture",
        "troubleshooting",
        "validation_rules",
        "unknown",
        "unsupported",
    ]
    reason: str = Field(min_length=1, max_length=500)


class ClarificationQuestions(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    questions: list[str]


class ToolSelection(BaseModel):
    """Names a tool. The service does not execute it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1, max_length=128)
    reason: str = Field(min_length=1, max_length=500)


class AssistantMetadata(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, max_length=2000)
