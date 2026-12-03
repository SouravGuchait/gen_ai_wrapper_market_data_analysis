import re

_FIGURE_MARKERS = (
    "sma",
    "ema",
    "macd",
    "return",
    "moving average",
    "bollinger",
    "atr",
    "rsi",
    "stochastic",
    "drawdown",
    "candle",
)
_DEFINITION_PREFIXES = ("what is ", "what's ", "whats ", "define ", "explain ")
_SCOPE = re.compile(
    r"(?:\bon\b|\bfor\b|\bof\b|\bvs\b|\bversus\b|\bcompare\b|\blast\b|\bmy\b|"
    r"\bportfolio\b|\b\d{4}-\d{2}-\d{2}\b)"
)


def asks_for_figures(message: str) -> bool:
    """True when the user wants Django analytics, not a definition."""
    lowered = message.lower().strip()
    if not any(marker in lowered for marker in _FIGURE_MARKERS):
        return False
    return not _is_definition(lowered)


def _is_definition(lowered: str) -> bool:
    if not lowered.startswith(_DEFINITION_PREFIXES):
        return False
    return _SCOPE.search(lowered) is None
