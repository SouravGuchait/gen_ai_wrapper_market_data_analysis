from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings, _env_file
from app.retrieval.document_loader import parse_approved_sources


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOG_FILE_PATH", raising=False)
    monkeypatch.delenv("DJANGO_API_BASE_URL", raising=False)
    monkeypatch.setattr("app.core.config._env_file", lambda: None)
    settings = Settings.model_validate({})
    assert settings.app_host == "127.0.0.1"
    assert settings.app_port == 8002
    assert str(settings.django_api_base_url) == "http://127.0.0.1:8501/"
    assert settings.django_api_host_header is None
    assert settings.django_timeout_seconds == 10
    assert settings.log_file_path == "/var/log/ai/app.log"
    assert settings.rule_reuse_similarity_threshold == 0.95
    assert settings.max_rule_generation_retries == 2
    assert settings.max_workflow_steps == 16
    assert settings.max_tool_executions == 3
    assert settings.redis_url == ""
    assert settings.mysql_mcp_enabled is False
    assert settings.mysql_mcp_approved_schema == ""


def test_settings_reject_port_outside_range() -> None:
    with pytest.raises(ValidationError):
        _ = Settings.model_validate({"app_port": 0})


def test_explicit_env_file_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / "service.env"
    env_file.write_text("APP_PORT=8002\n", encoding="utf-8")
    monkeypatch.setenv("APP_ENV_FILE", str(env_file))
    assert _env_file() == str(env_file)


def test_settings_reject_nonpositive_timeout() -> None:
    with pytest.raises(ValidationError):
        _ = Settings.model_validate({"django_timeout_seconds": 0})


def test_settings_reject_unknown_log_level() -> None:
    with pytest.raises(ValidationError):
        _ = Settings.model_validate({"log_level": "TRACE"})


def test_rag_approved_sources_is_a_comma_separated_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_APPROVED_SOURCES", raising=False)
    monkeypatch.setattr("app.core.config._env_file", lambda: None)
    settings = Settings.model_validate({})
    sources = parse_approved_sources(settings.rag_approved_sources)
    assert "rag_docs/RETRIEVAL_AND_CACHE.md" in sources
    assert "rag_docs/MARKET_DATA_CONTEXT.md" in sources
    assert "rag_docs/VALIDATION_RULE_GUIDE.md" in sources
    assert "rag_docs/USER_ANALYTICS_GUIDANCE.md" in sources
    assert "rag_docs/PORTFOLIO_AND_CATALOUGE_GUIDE.md" in sources
    assert "docs/CODING_STANDARDS.md" not in sources
    assert "docs/DJANGO_BACKEND_CONTEXT.md" not in sources


def test_pinecone_index_name_accepts_index_name_alias() -> None:
    settings = Settings.model_validate({"INDEX_NAME": "market-data-knowledge", "CLOUD": "AWS"})
    assert settings.pinecone_index_name == "market-data-knowledge"
    assert settings.pinecone_cloud == "AWS"


def test_rules_index_name_defaults_and_stays_separate_from_knowledge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PINECONE_RULES_INDEX_NAME", raising=False)
    monkeypatch.setattr("app.core.config._env_file", lambda: None)
    settings = Settings.model_validate({"PINECONE_INDEX_NAME": "market-data-knowledge"})
    assert settings.pinecone_rules_index_name == "market-data-approved-rules"
    assert settings.pinecone_index_name == "market-data-knowledge"


def test_blank_pinecone_index_name_falls_back_to_index_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PINECONE_INDEX_NAME", raising=False)
    monkeypatch.setenv("INDEX_NAME", "market-data-knowledge")
    monkeypatch.setattr("app.core.config._env_file", lambda: None)
    settings = Settings.model_validate({"PINECONE_INDEX_NAME": ""})
    assert settings.pinecone_index_name == "market-data-knowledge"
