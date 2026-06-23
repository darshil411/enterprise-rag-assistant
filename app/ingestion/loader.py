from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader # pyright: ignore[reportMissingImports]

from app.utils.logger import logger


def load_pdf_documents(data_dir: Path):

    pdf_files = list(data_dir.glob("*.pdf"))

    logger.info(f"Found {len(pdf_files)} PDF files")

    for pdf_file in pdf_files:

        try:
            loader = PyPDFLoader(str(pdf_file))

            logger.info(f"Loading file: {pdf_file.name}")

            for doc in loader.lazy_load():

                # enrich metadata
                doc.metadata["source_file"] = pdf_file.name

                yield doc

        except Exception as e:

            logger.error(f"Failed loading {pdf_file.name}: {e}")

def load_single_pdf(pdf_file: Path):
    try:
        loader = PyPDFLoader(str(pdf_file))
        logger.info(f"Loading file: {pdf_file.name}")
        for doc in loader.lazy_load():
            # enrich metadata
            doc.metadata["source_file"] = pdf_file.name
            yield doc
    except Exception as e:
        logger.error(f"Failed loading {pdf_file.name}: {e}")