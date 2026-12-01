import pytest

from app.rules.exceptions import RulePayloadRejected, RuleUpstreamInvalid
from app.rules.payload import (
    compile_approved_config,
    metadata_values,
    prepare_rule,
    rule_vector_id,
)
from app.rules.schemas import RECORD_TYPE, CompiledConfig, OwnedRule

_CONFIG_ID = "4e3ac2e0-08c0-4b8f-b1f5-119d74675b6d"
_JWT = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.signature12"


def _document(asset_type: str = "ohlcv") -> dict[str, object]:
    column = "close"
    message = "close must be greater than zero"
    if asset_type == "tick":
        column = "quantity"
        message = "quantity must be positive"
    return {
        "schema_version": 1,
        "asset_type": asset_type,
        "rules": [
            {
                "rule_id": "positive_value",
                "column": column,
                "operator": "greater_than",
                "value": 0,
                "severity": "error",
                "message": message,
            }
        ],
    }


def _owned(compiled: CompiledConfig, status: str = "approved") -> OwnedRule:
    asset_type = compiled.asset_type
    if asset_type == "":
        asset_type = "ohlcv"
    return OwnedRule(
        configuration_id=_CONFIG_ID,
        asset_type=asset_type,
        version=2,
        status=status,
        description="  close   must   be positive  ",
        schema_version=compiled.schema_version,
        rules=tuple(compiled.rules),
    )


def test_compile_keeps_a_close_column_rule() -> None:
    compiled = compile_approved_config(_document(), "ohlcv")
    assert compiled.rules[0].column == "close"
    assert "close" in compiled.model_dump_json()


def test_compile_skips_empty_rules() -> None:
    empty_rules = compile_approved_config(
        {"schema_version": 1, "asset_type": "ohlcv", "rules": []},
        "ohlcv",
    )
    assert empty_rules.rules == []
    assert compile_approved_config(None, "ohlcv").rules == []
    assert compile_approved_config({}, "ohlcv").rules == []


def test_prepare_rule_uses_one_vector_id_and_allowed_metadata() -> None:
    compiled = compile_approved_config(_document(), "ohlcv")
    prepared = prepare_rule(_owned(compiled), "7")
    assert prepared.vector_id == rule_vector_id("7", _CONFIG_ID)
    assert prepared.vector_id == f"rule:7:{_CONFIG_ID}"
    assert prepared.metadata.description == "close must be positive"
    values = metadata_values(prepared.metadata)
    assert set(values) == {
        "record_type",
        "user_id",
        "configuration_id",
        "version",
        "asset_type",
        "description",
        "compiled_config_json",
        "updated_at",
    }
    assert values["record_type"] == RECORD_TYPE
    assert values["version"] == 2
    assert isinstance(values["version"], int)
    rendered = str(values)
    assert "Bearer" not in rendered
    assert _JWT not in rendered
    assert "trades" not in rendered


@pytest.mark.parametrize(
    "raw",
    [
        {"schema_version": 1, "asset_type": "ohlcv", "trades": [{"price": 1}], "rules": []},
        {
            "schema_version": 1,
            "asset_type": "ohlcv",
            "rules": [
                {
                    "rule_id": "row",
                    "column": "close",
                    "operator": "greater_than",
                    "severity": "error",
                    "message": "close",
                    "jwt": _JWT,
                }
            ],
        },
        {
            "schema_version": 1,
            "asset_type": "ohlcv",
            "rules": [
                {
                    "rule_id": "secret",
                    "column": "close",
                    "operator": "greater_than",
                    "severity": "error",
                    "message": "api_key=super-secret",
                }
            ],
        },
    ],
)
def test_compile_rejects_market_data_and_secrets(raw: dict[str, object]) -> None:
    with pytest.raises(RulePayloadRejected):
        compile_approved_config(raw, "ohlcv")


def test_prepare_rejects_a_jwt_in_the_description() -> None:
    compiled = compile_approved_config(_document(), "ohlcv")
    rule = OwnedRule(
        configuration_id=_CONFIG_ID,
        asset_type="ohlcv",
        version=1,
        status="approved",
        description=f"close must be positive {_JWT}",
        schema_version=compiled.schema_version,
        rules=tuple(compiled.rules),
    )
    with pytest.raises(RulePayloadRejected):
        prepare_rule(rule, "7")


def test_compile_rejects_an_asset_type_mismatch() -> None:
    with pytest.raises(RulePayloadRejected):
        compile_approved_config(_document("tick"), "ohlcv")


def test_compile_rejects_an_unknown_asset_type() -> None:
    with pytest.raises(RuleUpstreamInvalid):
        compile_approved_config(_document(), "options")
