import re
from dataclasses import dataclass
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.rules.schemas import CompiledConfig, CompiledRuleItem

AllowlistStatus = Literal["ok", "ambiguous", "unsupported", "invalid_schema"]
_SEVERITIES = frozenset({"error", "warning"})
_VALUE_OPERATORS = frozenset({"greater_than", "greater_than_or_equal", "less_than"})
_COLUMN_OPERATORS = frozenset({"greater_than_or_equal_column", "less_than_or_equal_column"})
_NUMERIC = frozenset({"number", "integer"})
_TEXT_TYPES = frozenset({"string", "date", "datetime"})
_MAX_RULES = 100
_RULE_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
_PublishValue = str | int | float | list[str | int | float]
_EMPTY_ISSUE = ""
_MISSING_RULES = "No validation rules were produced"


class SchemaColumn(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    name: str
    type: str = ""


class SchemaOperator(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    name: str
    required_fields: list[str] = Field(default_factory=list)


class DjangoRuleSchema(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    schema_version: int
    asset_type: str
    columns: list[SchemaColumn]
    operators: list[SchemaOperator]


@dataclass(frozen=True)
class AllowlistVerdict:
    status: AllowlistStatus
    issues: tuple[str, ...]


class SchemaAllowlist:
    """Columns and operators returned by Django for one asset type."""

    def __init__(self, schema: DjangoRuleSchema) -> None:
        self.schema_version = schema.schema_version
        self.asset_type = schema.asset_type
        self._columns = {column.name: column.type for column in schema.columns}
        self._operators = {
            operator.name: frozenset(operator.required_fields) for operator in schema.operators
        }

    def summary(self) -> str:
        columns = ", ".join(f"{name}:{column_type}" for name, column_type in self._columns.items())
        return (
            f"schema_version={self.schema_version}; asset_type={self.asset_type}; "
            f"columns={columns}"
        )

    def operations(self) -> str:
        return ", ".join(sorted(self._operators))

    def verdict(self, config: CompiledConfig) -> AllowlistVerdict:
        header = self._header(config)
        if header is not None:
            return header
        return self._rules(config)

    def _header(self, config: CompiledConfig) -> AllowlistVerdict | None:
        issue = _header_issue(config, self.schema_version, self.asset_type)
        if issue == _EMPTY_ISSUE:
            return None
        status: Literal["ambiguous", "invalid_schema"] = "invalid_schema"
        if issue == _MISSING_RULES:
            status = "ambiguous"
        return AllowlistVerdict(status, (issue,))

    def _rules(self, config: CompiledConfig) -> AllowlistVerdict:
        seen: set[str] = set()
        for index, rule in enumerate(config.rules):
            found = self._one_rule(rule, index, seen)
            if found.status != "ok":
                return found
            seen.add(rule.rule_id)
        return AllowlistVerdict("ok", ())

    def _one_rule(self, rule: CompiledRuleItem, index: int, seen: set[str]) -> AllowlistVerdict:
        prefix = f"rules[{index}]"
        if rule.rule_id in seen:
            return AllowlistVerdict("invalid_schema", (f"{prefix}.rule_id must be unique",))
        identity = self._identity(rule, prefix)
        if identity is not None:
            return identity
        return self._operands(rule, prefix)

    def _identity(self, rule: CompiledRuleItem, prefix: str) -> AllowlistVerdict | None:
        found = _named_issue(rule, prefix, self._operators, self._columns)
        if found is not None:
            return found
        if _metadata_ok(rule):
            return None
        return AllowlistVerdict(
            "invalid_schema",
            (f"{prefix} has an invalid severity, rule_id, or message",),
        )

    def _operands(self, rule: CompiledRuleItem, prefix: str) -> AllowlistVerdict:
        required = self._operators[rule.operator]
        if "value" in required:
            return self._threshold(rule, prefix)
        if "compare_column" in required:
            return self._compare(rule, prefix)
        return self._set_or_ok(rule, prefix, required)

    def _threshold(self, rule: CompiledRuleItem, prefix: str) -> AllowlistVerdict:
        if rule.value == "":
            return AllowlistVerdict("ambiguous", (f"{prefix}.value is missing",))
        if _scalar_ok(rule.value, self._columns[rule.column]):
            return AllowlistVerdict("ok", ())
        return AllowlistVerdict("invalid_schema", (f"{prefix}.value has the wrong type",))

    def _compare(self, rule: CompiledRuleItem, prefix: str) -> AllowlistVerdict:
        other = rule.compare_column.strip()
        if other == "":
            return AllowlistVerdict("ambiguous", (f"{prefix}.compare_column is missing",))
        column_type = self._columns[rule.column]
        if other in self._columns and _compatible(column_type, self._columns[other]):
            return AllowlistVerdict("ok", ())
        return AllowlistVerdict("invalid_schema", (f"{prefix}.compare_column is not allowed",))

    def _set_or_ok(
        self,
        rule: CompiledRuleItem,
        prefix: str,
        required: frozenset[str],
    ) -> AllowlistVerdict:
        if "values" in required:
            return self._members(rule, prefix)
        return AllowlistVerdict("ok", ())

    def _members(self, rule: CompiledRuleItem, prefix: str) -> AllowlistVerdict:
        if len(rule.values) == 0:
            return AllowlistVerdict("ambiguous", (f"{prefix}.values is missing",))
        column_type = self._columns[rule.column]
        if all(_scalar_ok(value, column_type) for value in rule.values):
            return AllowlistVerdict("ok", ())
        return AllowlistVerdict(
            "invalid_schema",
            (f"{prefix}.values has a value of the wrong type",),
        )


def publish_config(config: CompiledConfig) -> CompiledConfig:
    return CompiledConfig(
        schema_version=config.schema_version,
        asset_type=config.asset_type,
        rules=[publish_rule(rule) for rule in config.rules],
    )


def publish_rule(item: CompiledRuleItem) -> CompiledRuleItem:
    published = CompiledRuleItem(
        rule_id=item.rule_id,
        column=item.column,
        operator=item.operator,
        severity=item.severity,
        message=item.message,
    )
    update = _publish_update(item)
    if len(update) == 0:
        return published
    return published.model_copy(update=update)


def _header_issue(config: CompiledConfig, schema_version: int, asset_type: str) -> str:
    if config.schema_version != schema_version or config.asset_type != asset_type:
        return "schema_version or asset_type does not match the server schema"
    return _rule_count_issue(len(config.rules))


def _rule_count_issue(count: int) -> str:
    if count == 0:
        return _MISSING_RULES
    if count > _MAX_RULES:
        return "A configuration can contain at most 100 rules"
    return _EMPTY_ISSUE


def _named_issue(
    rule: CompiledRuleItem,
    prefix: str,
    operators: dict[str, frozenset[str]],
    columns: dict[str, str],
) -> AllowlistVerdict | None:
    if rule.operator not in operators:
        return AllowlistVerdict("unsupported", (f"{prefix}.operator is not supported",))
    if rule.column not in columns:
        return AllowlistVerdict("invalid_schema", (f"{prefix}.column is not allowed",))
    return None


def _metadata_ok(rule: CompiledRuleItem) -> bool:
    if rule.severity not in _SEVERITIES:
        return False
    if _RULE_ID.fullmatch(rule.rule_id) is None:
        return False
    return rule.message.strip() != ""


def _compatible(left: str, right: str) -> bool:
    if left in _NUMERIC and right in _NUMERIC:
        return True
    return left == right


def _scalar_ok(value: str | int | float, column_type: str) -> bool:
    if isinstance(value, bool):
        return False
    if column_type in _NUMERIC:
        return _numeric_ok(value, column_type)
    return _text_ok(value, column_type)


def _numeric_ok(value: str | int | float, column_type: str) -> bool:
    if column_type == "integer":
        return isinstance(value, int)
    return isinstance(value, int | float)


def _text_ok(value: str | int | float, column_type: str) -> bool:
    if column_type not in _TEXT_TYPES:
        return False
    return isinstance(value, str) and value.strip() != ""


def _publish_update(item: CompiledRuleItem) -> dict[str, _PublishValue]:
    if item.operator in _VALUE_OPERATORS:
        return {"value": item.value}
    if item.operator in _COLUMN_OPERATORS:
        return {"compare_column": item.compare_column}
    return _publish_values(item)


def _publish_values(item: CompiledRuleItem) -> dict[str, _PublishValue]:
    if item.operator == "in_set":
        return {"values": list(item.values)}
    return {}
