import asyncio
import logging
import sys

from pinecone import PineconeAsyncio

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.retrieval.exceptions import RetrievalNotConfigured
from app.retrieval.index_admin import (
    IndexCreateReport,
    PineconeIndexControl,
    ensure_vector_index,
    index_create_request,
)


async def create_approved_index() -> IndexCreateReport:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_file_path, allow_fallback=True)
    request = index_create_request(settings)
    key = settings.pinecone_api_key.get_secret_value().strip()
    if key == "":
        raise RetrievalNotConfigured("Pinecone is not configured")
    admin = PineconeIndexControl(PineconeAsyncio(api_key=key))
    try:
        return await ensure_vector_index(admin, request)
    finally:
        await admin.close()


def main() -> int:
    report = asyncio.run(create_approved_index())
    logger = logging.getLogger(__name__)
    logger.info(
        "rag_index_report status=%s name=%s host=%s",
        report.status,
        report.name,
        report.host,
    )
    if report.status == "exists":
        logger.warning(
            "rag_index_exists delete a document-schema index in the Pinecone "
            "console, then re-run this command"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
