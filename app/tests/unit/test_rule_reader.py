import asyncio
import json

import httpx
import pytest

from app.clients.django import DjangoClient
from app.rules.exceptions import RuleNotFound, RulePayloadRejected, RuleUpstreamInvalid
from app.rules.reader import DjangoApprovedRuleReader

_CONFIG_ID = "4e3ac2e0-08c0-4b8f-b1f5-119d74675b6d"


def _body(
    *,
    status: str,
    compiled: object,
    configuration_id: str = _CONFIG_ID,
    asset_type: str = "ohlcv",
    version: int = 1,
    description: str = "close must be positive",
) -> dict[str, object]:
    return {
        "success": True,
        "message": "Validation configuration retrieved",
        "data": {
            "id": configuration_id,
            "asset_type": asset_type,
            "current_version": {
                "version": version,
                "description": description,
                "status": status,
                "compiled_config": compiled,
            },
        },
    }


def _compiled() -> dict[str, object]:
    return {
        "schema_version": 1,
        "asset_type": "ohlcv",
        "rules": [
            {
                "rule_id": "close_positive",
                "column": "close",
                "operator": "greater_than",
                "value": 0,
                "severity": "error",
                "message": "close must be greater than zero",
            }
        ],
    }


def _reader(status_code: int, payload: object) -> DjangoApprovedRuleReader:
    content = payload if isinstance(payload, str) else json.dumps(payload)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text=content)

    client = DjangoClient("http://django.test/", transport=httpx.MockTransport(handler))
    return DjangoApprovedRuleReader(client)


def test_reader_parses_an_approved_configuration() -> None:
    reader = _reader(200, _body(status="approved", compiled=_compiled()))
    rule = asyncio.run(reader.read(_CONFIG_ID, "Bearer token"))
    assert rule.status == "approved"
    assert rule.rules[0].column == "close"


def test_reader_ignores_a_draft_even_when_it_contains_trades() -> None:
    reader = _reader(
        200,
        _body(status="draft", compiled={"trades": [{"price": 10}], "compiled_config": None}),
    )
    rule = asyncio.run(reader.read(_CONFIG_ID, "Bearer token"))
    assert rule.status == "draft"
    assert rule.rules == ()


def test_reader_rejects_market_data_on_an_approved_configuration() -> None:
    reader = _reader(200, _body(status="approved", compiled={"trades": [{"price": 1}]}))
    with pytest.raises(RulePayloadRejected):
        asyncio.run(reader.read(_CONFIG_ID, "Bearer token"))


def test_reader_maps_not_found_and_a_mismatched_id() -> None:
    missing = _reader(404, {"success": False, "data": None})
    with pytest.raises(RuleNotFound):
        asyncio.run(missing.read(_CONFIG_ID, "Bearer token"))
    mismatched = _reader(
        200,
        _body(status="approved", compiled=_compiled(), configuration_id="other"),
    )
    with pytest.raises(RuleUpstreamInvalid):
        asyncio.run(mismatched.read(_CONFIG_ID, "Bearer token"))
