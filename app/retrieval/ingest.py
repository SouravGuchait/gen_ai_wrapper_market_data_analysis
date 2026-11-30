import argparse
import asyncio
import logging
import sys

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.retrieval.factory import create_retrieval_resources
from app.retrieval.schemas import IngestionReport


async def ingest_approved() -> list[IngestionReport]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_file_path, allow_fallback=True)
    resources = create_retrieval_resources(settings)
    try:
        return await resources.pipeline.ingest_approved()
    finally:
        await resources.aclose()


async def delete_document(document_id: str) -> IngestionReport:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_file_path, allow_fallback=True)
    resources = create_retrieval_resources(settings)
    try:
        return await resources.pipeline.delete_document(document_id)
    finally:
        await resources.aclose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest approved documentation into Pinecone.")
    parser.add_argument("action", choices=("ingest", "delete"), nargs="?", default="ingest")
    parser.add_argument("--document-id", default="")
    args = parser.parse_args(argv)
    if args.action == "delete":
        if args.document_id.strip() == "":
            parser.error("--document-id is required for delete")
        report = asyncio.run(delete_document(args.document_id.strip()))
        _print_report(report)
        return 0
    for report in asyncio.run(ingest_approved()):
        _print_report(report)
    return 0


def _print_report(report: IngestionReport) -> None:
    logging.getLogger(__name__).info(
        "rag_ingest_report document_id=%s source=%s status=%s chunks=%d",
        report.document_id,
        report.source_path,
        report.status,
        report.chunk_count,
    )


if __name__ == "__main__":
    sys.exit(main())
