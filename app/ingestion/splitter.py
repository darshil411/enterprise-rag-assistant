from langchain_text_splitters import RecursiveCharacterTextSplitter # pyright: ignore[reportMissingImports]
from app.config.settings import (
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

from app.utils.logger import logger


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)


def split_documents(documents):

    logger.info("Starting document chunking")

    chunks = text_splitter.split_documents(documents)

    logger.info(f"Generated {len(chunks)} chunks")

    return chunks