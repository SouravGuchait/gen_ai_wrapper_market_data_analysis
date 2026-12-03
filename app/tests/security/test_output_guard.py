import pytest

from app.security.exceptions import GuardrailBlocked
from app.security.output_guard import OutputGuardrail
from app.security.pipeline import GuardrailPipeline
from app.security.schemas import CODE_EXFILTRATION

_JWT = "eyJaaaaaaaaaa.bbbbbbbbbbb.ccccccccccc"
_KEY = "xai-abcdefghijklmnopqrstuvwxyz123456"


def test_output_redacts_secrets_infrastructure_and_repository_paths() -> None:
    text = "\n".join(
        [
            f"jwt={_JWT}",
            f"key={_KEY}",
            "sk=sk-abcdefghijklmnopqrstuvwxyz",
            "pinecone=pcsk_abcdefghijklmnopqrstuvwxyz",
            "aws=AKIAIOSFODNN7EXAMPLE",
            "mysql=mysql://reader:secret@db.internal/market",
            "redis=redis://cache.internal:6379/0",
            "broker=amqp://guest:guest@queue.internal/",
            "vpc=vpc-0123456789abcdef subnet=subnet-0123456789abcdef",
            "nat=nat-0123456789abcdef instance=i-0123456789abcdef",
            "path=docs/ARCHITECTURE.md extra=apps/accounts/views.py",
            "endpoint=GET /api/v1/analytics/drawdown/ extra=/api/v1/analytics/sma/",
            "Traceback (most recent call last):",
            '  File "app/main.py", line 3, in <module>',
            "ValueError: boom",
        ]
    )
    cleaned = OutputGuardrail().redact(text)
    assert _JWT not in cleaned
    assert "xai-" not in cleaned
    assert "sk-" not in cleaned
    assert "pcsk_" not in cleaned
    assert "AKIA" not in cleaned
    assert "mysql://" not in cleaned
    assert "redis://" not in cleaned
    assert "amqp://" not in cleaned
    assert "vpc-" not in cleaned
    assert "subnet-" not in cleaned
    assert "nat-" not in cleaned
    assert "i-0123456789abcdef" not in cleaned
    assert "GET /api/v1/analytics" not in cleaned
    assert "/api/v1/analytics/" not in cleaned
    assert "docs/ARCHITECTURE.md" not in cleaned
    assert "apps/accounts/views.py" not in cleaned
    assert "app/main.py" not in cleaned
    assert "Traceback" not in cleaned
    assert "ValueError" not in cleaned


def test_public_titles_hide_repository_paths() -> None:
    guard = OutputGuardrail()
    assert guard.public_title("rag_docs/RETRIEVAL_AND_CACHE.md") == "Retrieval and cache"
    assert guard.public_title("rag_docs/USER_ANALYTICS_GUIDANCE.md") == "Analytics setup"
    assert (
        guard.public_title("rag_docs/PORTFOLIO_AND_CATALOUGE_GUIDE.md") == "Portfolio and catalogue"
    )
    assert guard.public_title("Architecture") == "Architecture"
    assert guard.public_title("apps/accounts/views.py") == "Approved documentation"


def test_tool_and_rule_allowlists() -> None:
    guard = OutputGuardrail()
    assert guard.check_tool_name("SMA").allowed is True
    assert guard.check_tool_name("shell").allowed is False
    assert guard.check_tool_name("shell").threat_category == CODE_EXFILTRATION
    allowed = guard.check_rule("high", "greater_than_or_equal_column", "ohlcv")
    assert allowed.allowed is True
    assert allowed.sanitized_text == "high:greater_than_or_equal_column"
    rejected = guard.check_rule("password", "equal", "ohlcv")
    assert rejected.allowed is False
    assert guard.check_rule("price", "greater_than", "tick").allowed is True
    assert guard.check_rule("side", "in_set", "tick").allowed is True
    assert guard.check_rule("adjusted_close", "greater_than", "ohlcv").allowed is True
    assert guard.check_rule("close", "greater_than", "tick").allowed is False
    assert guard.check_rule("close", "greater_than", "trades").allowed is False


def test_executable_model_output_is_blocked(caplog: pytest.LogCaptureFixture) -> None:
    pipeline = GuardrailPipeline(4000)
    with caplog.at_level("INFO"), pytest.raises(GuardrailBlocked):
        pipeline.screen_output("DROP TABLE market_data", "req-9", "21")
    assert "DROP TABLE" not in caplog.text
    assert "request_id=req-9" in caplog.text
    assert "user_id=21" in caplog.text
