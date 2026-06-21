from app.retrieval.vectorstore import (
    get_vectorstore
)

from app.config.settings import (
    BATCH_SIZE
)

from app.utils.logger import logger


def batch_generator(items, batch_size):

    for i in range(0, len(items), batch_size):

        yield items[i:i + batch_size]


def index_documents(chunks):

    logger.info("Starting indexing pipeline")

    vectorstore = get_vectorstore()

    total_chunks = len(chunks)

    logger.info(f"Total chunks: {total_chunks}")

    for batch_num, batch in enumerate(
        batch_generator(chunks, BATCH_SIZE),
        start=1
    ):

        logger.info(
            f"Indexing batch {batch_num}"
        )

        vectorstore.add_documents(batch)

    logger.info("Indexing completed")

    print(f"Indexed {total_chunks} chunks")