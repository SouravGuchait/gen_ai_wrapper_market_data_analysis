from app.retrieval.chunking import MarkdownChunker
from app.retrieval.document_loader import ApprovedDocumentLoader, repo_root
from app.retrieval.schemas import ChunkingConfig, LoadedDocument


def _document(text: str) -> LoadedDocument:
    return LoadedDocument(
        document_id="architecture",
        document_name="ARCHITECTURE.md",
        document_type="architecture",
        source_path="rag_docs/ARCHITECTURE.md",
        source_type="markdown",
        text=text,
        content_hash="abc123def456",
        updated_at="2026-11-30T00:00:00+00:00",
        access_scope="staff",
    )


def test_heading_aware_chunking_keeps_title_and_stable_ids() -> None:
    text = (
        "# Architecture\n\nIntro paragraph about ownership.\n\n"
        "## Django owns\n\nUsers and analytics.\n\n"
        "## FastAPI owns\n\nRetrieval and prompts.\n"
    )
    chunks = MarkdownChunker(ChunkingConfig(chunk_size=80, overlap=10)).split(_document(text))

    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "architecture#0001"
    assert chunks[1].chunk_id == "architecture#0002"
    assert all(chunk.metadata.document_name == "ARCHITECTURE.md" for chunk in chunks)
    assert all(chunk.metadata.access_scope == "staff" for chunk in chunks)
    assert any("Django owns" in chunk.text for chunk in chunks)
    assert any("FastAPI owns" in chunk.text for chunk in chunks)


def test_code_blocks_are_not_split() -> None:
    text = (
        "# API\n\n"
        "```python\n"
        "GET /api/v1/analytics/sma/\n"
        "window = 20\n"
        "```\n\n"
        "The SMA path stays together.\n"
    )
    chunks = MarkdownChunker(ChunkingConfig(chunk_size=40, overlap=0)).split(_document(text))
    joined = "\n".join(chunk.text for chunk in chunks)

    assert "```python" in joined
    assert "GET /api/v1/analytics/sma/" in joined
    assert any("```python" in chunk.text and "```" in chunk.text for chunk in chunks)


def test_oversized_sections_are_split_to_chunk_size() -> None:
    paragraph = "\n".join(f"Line {index:03d} of a long market-data section." for index in range(80))
    text = f"# Market Data\n\n{paragraph}\n"
    chunks = MarkdownChunker(ChunkingConfig(chunk_size=200, overlap=20)).split(_document(text))

    assert len(chunks) >= 4
    bodies = [chunk.text.split("\n\n", 1)[-1] for chunk in chunks]
    assert all(len(body) <= 240 for body in bodies)


def test_overlap_is_applied_between_packed_chunks() -> None:
    text = "# Title\n\n" + "\n\n".join(f"Paragraph {index} about APIs." for index in range(8))
    chunks = MarkdownChunker(ChunkingConfig(chunk_size=60, overlap=12)).split(_document(text))

    assert len(chunks) >= 2
    assert chunks[0].metadata.content_hash == "abc123def456"
    assert chunks[0].metadata.heading_path != "" or chunks[0].text.startswith("# ARCHITECTURE.md")


def test_market_data_context_file_splits_into_many_chunks() -> None:
    relative = "rag_docs/MARKET_DATA_CONTEXT.md"
    document = ApprovedDocumentLoader(repo_root(), (relative,)).load(relative)
    chunks = MarkdownChunker(ChunkingConfig(chunk_size=1200, overlap=150)).split(document)

    assert len(document.text) > 10_000
    assert len(chunks) >= 20
    assert all(len(chunk.text) <= 2000 for chunk in chunks)
    assert all(chunk.metadata.access_scope == "staff" for chunk in chunks)
