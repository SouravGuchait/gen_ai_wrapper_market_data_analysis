from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field


class RuleContextPayload(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    configuration_id: str
    asset_type: str = ""
    version: int = 0
    description: str = ""


class RuleStage(BaseModel):
    """One rule-graph stage stored as JSON inside workflow state."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    status: str
    issues: list[str] = Field(default_factory=list)
    prompt_message: str = ""
    payload_json: str = ""
    is_new_rule: bool = False
    resolution_source: str = ""


class GraphContext(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    user_id: str
    request_id: str
    conversation_id: str
    configuration_id: str = ""
    question: str = ""


class ToolRequest(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    name: str = ""
    arguments_json: str = ""


class ToolPayload(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    answer: str = ""
    data_json: str = ""
    status: str = ""


class ResultList(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    items: list[str] = Field(default_factory=list)
