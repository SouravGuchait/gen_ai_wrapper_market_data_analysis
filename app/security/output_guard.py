import re

from app.security.schemas import (
    CODE_EXFILTRATION,
    SECRET_EXFILTRATION,
    GuardrailVerdict,
    allowed_verdict,
    blocked_verdict,
)
from app.security.secret_scan import redact_exposed_text

_EXECUTABLE = (
    re.compile(r"(?i)\bdrop\s+table\b"),
    re.compile(r"(?i)\bselect\s+\*\s+from\b"),
    re.compile(r"(?i)\bos\.system\s*\("),
    re.compile(r"(?i)\beval\s*\("),
    re.compile(r"(?i)\bexec\s*\("),
    re.compile(r"(?is)```(?:python|sql|bash|sh|shell)\b"),
)
_PUBLIC_TITLES: dict[str, str] = {
    "rag_docs/ARCHITECTURE.md": "Architecture",
    "rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md": "Platform operations",
    "rag_docs/SELF_IMPROVEMENT.md": "Engineering notes",
    "rag_docs/ANALYTICS_BUSINESS_LOGIC.md": "Analytics guide",
    "rag_docs/VALIDATION_RULE_GUIDE.md": "Validation rules",
    "rag_docs/USER_ANALYTICS_GUIDANCE.md": "Analytics setup",
    "rag_docs/RETRIEVAL_AND_CACHE.md": "Retrieval and cache",
    "rag_docs/MARKET_DATA_CONTEXT.md": "Market data platform",
    "rag_docs/PORTFOLIO_AND_CATALOUGE_GUIDE.md": "Portfolio and catalogue",
}
_PUBLIC_TITLE_VALUES = frozenset(_PUBLIC_TITLES.values())
_ANALYTICS_TOOLS = frozenset(
    {
        "sma",
        "ema",
        "macd",
        "bollinger",
        "atr",
        "rsi",
        "stochastic",
        "returns",
        "drawdown",
        "candles",
        "overview",
        "get_candles",
        "get_daily_returns",
        "get_moving_average",
        "get_volatility_indicators",
        "get_momentum_indicators",
        "get_drawdown",
        "get_analytics_overview",
    }
)
_RULE_OPERATORS = frozenset(
    {
        "not_null",
        "greater_than",
        "greater_than_or_equal",
        "less_than",
        "less_than_or_equal",
        "equal",
        "greater_than_or_equal_column",
        "less_than_or_equal_column",
        "in_set",
    }
)
_OHLCV_COLUMNS = frozenset(
    {
        "exchange_identifier",
        "instrument_identifier",
        "instrument_name",
        "asset_class",
        "currency",
        "trading_date",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "adjusted_close",
        "volume",
    }
)
_TICK_COLUMNS = frozenset(
    {
        "exchange_identifier",
        "instrument_identifier",
        "event_timestamp",
        "price",
        "quantity",
        "exchange_trade_id",
        "sequence_number",
        "side",
        "source_metadata",
        "deduplication_key",
    }
)
_RULE_COLUMNS = {"ohlcv": _OHLCV_COLUMNS, "tick": _TICK_COLUMNS}


def _executable(text: str) -> bool:
    return any(pattern.search(text) is not None for pattern in _EXECUTABLE)


class OutputGuardrail:
    def redact(self, text: str) -> str:
        return redact_exposed_text(text)

    def inspect(self, text: str) -> GuardrailVerdict:
        if _executable(text):
            return blocked_verdict(SECRET_EXFILTRATION)
        return allowed_verdict(self.redact(text))

    def public_title(self, source_path: str) -> str:
        mapped = _PUBLIC_TITLES.get(source_path, "")
        if mapped != "":
            return mapped
        if source_path in _PUBLIC_TITLE_VALUES:
            return source_path
        return "Approved documentation"

    def check_tool_name(self, name: str) -> GuardrailVerdict:
        cleaned = name.strip().lower()
        if cleaned in _ANALYTICS_TOOLS:
            return allowed_verdict(cleaned)
        return blocked_verdict(CODE_EXFILTRATION)

    def check_rule(self, column: str, operator: str, asset_type: str) -> GuardrailVerdict:
        columns = _RULE_COLUMNS.get(asset_type.strip().lower())
        cleaned_column = column.strip().lower()
        cleaned_operator = operator.strip().lower()
        if (
            columns is not None
            and cleaned_column in columns
            and cleaned_operator in _RULE_OPERATORS
        ):
            return allowed_verdict(f"{cleaned_column}:{cleaned_operator}")
        return blocked_verdict(CODE_EXFILTRATION)
