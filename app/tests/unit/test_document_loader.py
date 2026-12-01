from pathlib import Path

import pytest

from app.retrieval.access import PUBLIC_SCOPE, PUBLIC_SOURCES, STAFF_SCOPE
from app.retrieval.document_loader import ApprovedDocumentLoader, parse_approved_sources, repo_root
from app.retrieval.exceptions import SensitiveContentError, SourceNotApproved


def test_loader_reads_allowlisted_markdown(tmp_path: Path) -> None:
    docs = tmp_path / "rag_docs"
    docs.mkdir()
    target = docs / "ARCHITECTURE.md"
    target.write_text("# Architecture\n\nFastAPI owns retrieval.\n", encoding="utf-8")
    loader = ApprovedDocumentLoader(tmp_path, ("rag_docs/ARCHITECTURE.md",))

    document = loader.load("rag_docs/ARCHITECTURE.md")

    assert document.document_id == "architecture"
    assert document.document_type == "architecture"
    assert document.access_scope == STAFF_SCOPE
    assert "FastAPI owns retrieval" in document.text
    assert len(document.content_hash) == 64


def test_loader_rejects_feature_files_and_secrets(tmp_path: Path) -> None:
    (tmp_path / "features").mkdir()
    (tmp_path / "features" / "FEATURE_006.md").write_text("# Feature\n", encoding="utf-8")
    secret = tmp_path / "docs"
    secret.mkdir()
    (secret / "SECRETS.md").write_text(
        "key=xai-abcdefghijklmnopqrstuvwxyz123456\n", encoding="utf-8"
    )
    loader = ApprovedDocumentLoader(
        tmp_path,
        ("features/FEATURE_006.md", "docs/SECRETS.md"),
    )

    with pytest.raises(SourceNotApproved):
        loader.load("features/FEATURE_006.md")
    with pytest.raises(SensitiveContentError):
        loader.load("docs/SECRETS.md")


def test_loader_rejects_paths_outside_the_allowlist(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Readme\n", encoding="utf-8")
    loader = ApprovedDocumentLoader(tmp_path, ("README.md",))

    with pytest.raises(SourceNotApproved):
        loader.load("docs/ARCHITECTURE.md")


def test_loader_maps_retrieval_and_cache_identity(tmp_path: Path) -> None:
    docs = tmp_path / "rag_docs"
    docs.mkdir()
    (docs / "RETRIEVAL_AND_CACHE.md").write_text(
        "# Retrieval\n\nRedis caches exact answers.\n",
        encoding="utf-8",
    )
    loader = ApprovedDocumentLoader(tmp_path, ("rag_docs/RETRIEVAL_AND_CACHE.md",))

    document = loader.load("rag_docs/RETRIEVAL_AND_CACHE.md")

    assert document.document_id == "retrieval-and-cache"
    assert document.document_type == "retrieval"
    assert document.access_scope == STAFF_SCOPE


def test_loader_maps_market_data_context_identity(tmp_path: Path) -> None:
    docs = tmp_path / "rag_docs"
    docs.mkdir()
    (docs / "MARKET_DATA_CONTEXT.md").write_text(
        "# Market Data\n\nUsers log in with JWT access tokens.\n",
        encoding="utf-8",
    )
    loader = ApprovedDocumentLoader(tmp_path, ("rag_docs/MARKET_DATA_CONTEXT.md",))

    document = loader.load("rag_docs/MARKET_DATA_CONTEXT.md")

    assert document.document_id == "market-data-context"
    assert document.document_type == "market-data"
    assert document.access_scope == STAFF_SCOPE


def test_portfolio_guide_is_a_staff_source() -> None:
    relative = "rag_docs/PORTFOLIO_AND_CATALOUGE_GUIDE.md"
    loader = ApprovedDocumentLoader(repo_root(), (relative,))
    document = loader.load(relative)

    assert document.document_id == "portfolio-and-catalogue"
    assert document.document_type == "portfolio"
    assert document.access_scope == STAFF_SCOPE
    assert relative not in PUBLIC_SOURCES


def test_public_guides_are_approved_and_omit_endpoints() -> None:
    loader = ApprovedDocumentLoader(repo_root(), tuple(sorted(PUBLIC_SOURCES)))
    for relative in PUBLIC_SOURCES:
        document = loader.load(relative)
        assert document.access_scope == PUBLIC_SCOPE
        assert "/api/v1/" not in document.text
        assert "```http" not in document.text
        assert "DailyOHLCV" not in document.text


def test_parse_approved_sources_strips_and_skips_blanks() -> None:
    parsed = parse_approved_sources(
        ' README.md , rag_docs/ARCHITECTURE.md, "rag_docs/RETRIEVAL_AND_CACHE.md" '
    )
    assert parsed == (
        "README.md",
        "rag_docs/ARCHITECTURE.md",
        "rag_docs/RETRIEVAL_AND_CACHE.md",
    )
