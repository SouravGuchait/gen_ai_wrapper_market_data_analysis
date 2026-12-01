from dataclasses import dataclass
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

RuleSyncStatus = Literal["indexed", "skipped"]
RECORD_TYPE = "approved_rule"
ASSET_TYPES = frozenset({"ohlcv", "tick", "both"})


class CompiledRuleItem(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    rule_id: str
    column: str
    operator: str
    severity: str
    message: str
    value: str | int | float = ""
    compare_column: str = ""
    values: list[str | int | float] = Field(default_factory=list)


class CompiledConfig(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    schema_version: int = 0
    asset_type: str = ""
    rules: list[CompiledRuleItem] = Field(default_factory=list)


class RuleMetadata(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    record_type: str
    user_id: str
    configuration_id: str
    version: int
    asset_type: str
    description: str
    compiled_config_json: str
    updated_at: str


@dataclass(frozen=True)
class OwnedRule:
    configuration_id: str
    asset_type: str
    version: int
    status: str
    description: str
    schema_version: int
    rules: tuple[CompiledRuleItem, ...]


@dataclass(frozen=True)
class PreparedRule:
    vector_id: str
    embedding_text: str
    metadata: RuleMetadata


@dataclass(frozen=True)
class ApprovedRuleVector:
    vector_id: str
    values: tuple[float, ...]
    metadata: RuleMetadata


@dataclass(frozen=True)
class RuleSyncResult:
    configuration_id: str
    version: int
    asset_type: str
    index_name: str
    status: RuleSyncStatus


@dataclass(frozen=True)
class RuleSearchHit:
    score: float
    description: str
    version: int
    compiled_config_json: str
    configuration_id: str
    asset_type: str
    user_id: str
    record_type: str


@dataclass(frozen=True)
class RuleSearchQuery:
    user_id: str
    asset_type: str
    top_k: int
