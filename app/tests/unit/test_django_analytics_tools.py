from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app.tools.django_analytics import (
    CandlesTool,
    DailyReturnsTool,
    DrawdownInput,
    MovingAverageInput,
    MovingAverageTool,
    OverviewInput,
    VolatilityInput,
)

_TOOL_TIMEOUT = 10.0


def test_latest_sma_omits_dates_and_uses_the_candle_endpoint() -> None:
    tool = MovingAverageTool(_TOOL_TIMEOUT)
    parsed = MovingAverageInput.model_validate(
        {"instrument_symbol": "AAPL", "indicator": "sma", "timeframe": "1d", "window": 20}
    )
    params = tool.parameters(parsed)

    assert tool.endpoint(parsed) == "api/v1/analytics/sma/"
    assert tool.timeout_seconds == _TOOL_TIMEOUT
    assert params == {"instrument_symbol": "AAPL", "timeframe": "1d", "window": "20"}
    assert "start" not in params
    assert "start_date" not in params
    assert tool.facts(parsed).metric == "sma"


def test_explicit_candle_dates_are_forwarded() -> None:
    tool = MovingAverageTool(_TOOL_TIMEOUT)
    parsed = MovingAverageInput.model_validate(
        {
            "instrument_symbol": "AAPL",
            "exchange_code": "XNAS",
            "indicator": "ema",
            "timeframe": "1d",
            "window": 20,
            "start": "2024-01-01T00:00:00Z",
            "end": "2024-02-01T00:00:00Z",
        }
    )
    params = tool.parameters(parsed)

    assert params["start"] == "2024-01-01T00:00:00Z"
    assert params["end"] == "2024-02-01T00:00:00Z"
    assert params["exchange_code"] == "XNAS"
    assert "start_date" not in params


def test_daily_returns_use_calendar_dates_not_a_timeframe() -> None:
    tool = DailyReturnsTool(_TOOL_TIMEOUT)
    parsed = tool.args_model().model_validate(
        {
            "instrument_name": "Acme",
            "return_type": "log",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
        }
    )
    params = tool.parameters(parsed)

    assert tool.endpoint(parsed) == "api/v1/analytics/returns/"
    assert params["return_type"] == "log"
    assert params["start_date"] == "2024-01-01"
    assert "timeframe" not in params
    assert "start" not in params


def test_candles_do_not_send_a_window() -> None:
    tool = CandlesTool(_TOOL_TIMEOUT)
    parsed = tool.args_model().model_validate({"portfolio_id": "core-book", "timeframe": "1h"})
    params = tool.parameters(parsed)

    assert params == {"portfolio_id": "core-book", "timeframe": "1h"}
    assert tool.facts(parsed).portfolio_id == "core-book"


def test_scope_identifiers_are_mutually_exclusive() -> None:
    with pytest.raises(ValidationError):
        MovingAverageInput.model_validate(
            {
                "instrument_id": 4,
                "instrument_symbol": "AAPL",
                "indicator": "sma",
                "timeframe": "1d",
            }
        )


def test_window_timeframe_and_span_are_rejected() -> None:
    with pytest.raises(ValidationError):
        MovingAverageInput.model_validate(
            {"instrument_symbol": "AAPL", "indicator": "sma", "timeframe": "1d", "window": 1}
        )
    with pytest.raises(ValidationError):
        MovingAverageInput.model_validate(
            {"instrument_symbol": "AAPL", "indicator": "sma", "timeframe": "2d", "window": 20}
        )
    start = datetime(2020, 1, 1, tzinfo=UTC)
    end = start + timedelta(days=3661)
    with pytest.raises(ValidationError):
        MovingAverageInput.model_validate(
            {
                "instrument_symbol": "AAPL",
                "indicator": "sma",
                "timeframe": "1d",
                "start": start.isoformat(),
                "end": end.isoformat(),
            }
        )


def test_macd_requires_fast_period_below_slow_period() -> None:
    tool = MovingAverageTool(_TOOL_TIMEOUT)
    with pytest.raises(ValidationError):
        MovingAverageInput.model_validate(
            {
                "instrument_symbol": "AAPL",
                "indicator": "macd",
                "timeframe": "1d",
                "fast_period": 26,
                "slow_period": 12,
            }
        )
    parsed = MovingAverageInput.model_validate(
        {"instrument_symbol": "AAPL", "indicator": "macd", "timeframe": "1d"}
    )
    params = tool.parameters(parsed)

    assert tool.endpoint(parsed) == "api/v1/analytics/macd/"
    assert params["fast_period"] == "12"
    assert params["slow_period"] == "26"
    assert params["signal_period"] == "9"
    assert "window" not in params


def test_volatility_defaults_match_the_django_contract() -> None:
    atr = VolatilityInput.model_validate(
        {"instrument_symbol": "AAPL", "indicator": "atr", "timeframe": "1d"}
    )
    bollinger = VolatilityInput.model_validate(
        {"instrument_symbol": "AAPL", "indicator": "bollinger", "timeframe": "1d"}
    )

    assert atr.window == 14
    assert bollinger.window == 20
    assert bollinger.std_multiplier == 2.0


def test_drawdown_rejects_an_inverted_calendar_range() -> None:
    with pytest.raises(ValidationError):
        DrawdownInput.model_validate(
            {"instrument_symbol": "AAPL", "start_date": "2024-02-01", "end_date": "2024-01-01"}
        )


def test_overview_rejects_unimplemented_metrics_without_a_timeframe() -> None:
    with pytest.raises(ValidationError):
        OverviewInput.model_validate({"instrument_symbol": "AAPL", "metrics": "sma"})
    with pytest.raises(ValidationError):
        OverviewInput.model_validate(
            {"instrument_symbol": "AAPL", "metrics": "volume", "timeframe": "1d"}
        )
    parsed = OverviewInput.model_validate(
        {"instrument_symbol": "AAPL", "metrics": "returns,drawdown"}
    )
    assert parsed.metrics == "returns,drawdown"
    assert parsed.timeframe == ""
