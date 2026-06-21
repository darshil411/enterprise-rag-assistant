from app.ingestion.loader import load_pdf_documents
from app.ingestion.splitter import split_documents

from app.config.settings import RAW_DATA_DIR

from app.utils.logger import logger


def build_ingestion_pipeline():

    logger.info("Starting ingestion pipeline")

    # lazy-loaded pages
    documents = list(load_pdf_documents(RAW_DATA_DIR))

    # chunking
    chunks = split_documents(documents)

    # enrich metadata
    for idx, chunk in enumerate(chunks):

        source = chunk.metadata.get("source_file", "unknown")
        page = chunk.metadata.get("page", "0")

        chunk_id = f"{source}_p{page}_c{idx}"

        chunk.metadata["chunk_id"] = chunk_id
        chunk.metadata["chunk_index"] = idx

    logger.info("Metadata enrichment completed")

    return chunks