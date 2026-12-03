from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.rules.schemas import CompiledConfig


class RuleContextResponse(BaseModel):
    configuration_id: str
    version: int
    asset_type: str
    index_name: str
    status: Literal["indexed", "skipped"]


class RuleInterpretResponse(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    configuration_id: str
    asset_type: str
    version: int
    status: Literal["candidate", "ambiguous", "unsupported", "invalid_schema", "failed"]
    is_new_rule: bool
    resolution_source: Literal[
        "mysql_approved_cache",
        "pinecone_approved_cache",
        "llm_generated",
        "",
    ]
    prompt_message: str
    compiled_config: CompiledConfig | None
    issues: list[str] = Field(default_factory=list)
