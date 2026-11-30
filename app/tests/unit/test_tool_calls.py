import pytest
from langchain_core.messages import AIMessage

from app.llm.exceptions import InvalidProviderResponse
from app.llm.providers.openai_compatible import _selected_calls


def test_tool_calls_keep_scalar_arguments_only() -> None:
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_moving_average",
                "args": {"instrument_symbol": "AAPL", "window": 20, "include_incomplete": False},
                "id": "call-1",
                "type": "tool_call",
            }
        ],
    )
    calls = _selected_calls(message)

    assert calls[0].name == "get_moving_average"
    assert calls[0].arguments["instrument_symbol"] == "AAPL"
    assert calls[0].arguments["window"] == 20
    assert calls[0].arguments["include_incomplete"] is False


def test_nested_tool_arguments_are_rejected() -> None:
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_moving_average",
                "args": {"instrument_symbol": {"nested": "AAPL"}},
                "id": "call-1",
                "type": "tool_call",
            }
        ],
    )
    with pytest.raises(InvalidProviderResponse):
        _selected_calls(message)
