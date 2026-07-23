from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredPowerPointLoader,
    UnstructuredHTMLLoader,
) # pyright: ignore[reportMissingImports]
from app.utils.logger import logger

def load_single_document(file_path: Path):
    try:
        ext = file_path.suffix.lower()
        logger.info(f"Loading file: {file_path.name}")
        
        if ext == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif ext in [".docx", ".doc"]:
            loader = UnstructuredWordDocumentLoader(str(file_path))
        elif ext in [".pptx", ".ppt"]:
            loader = UnstructuredPowerPointLoader(str(file_path))
        elif ext in [".html", ".htm"]:
            loader = UnstructuredHTMLLoader(str(file_path))
        else:
            logger.warning(f"Unsupported file format: {ext}")
            return

        for doc in loader.lazy_load():
            doc.metadata["source_file"] = file_path.name
            yield doc
    except Exception as e:
        logger.error(f"Failed loading {file_path.name}: {e}")

def load_documents(data_dir: Path):
    # Supported extensions
    extensions = ["*.pdf", "*.docx", "*.doc", "*.pptx", "*.ppt", "*.html", "*.htm"]
    all_files = []
    
    for ext in extensions:
        all_files.extend(list(data_dir.glob(ext)))
        
    logger.info(f"Found {len(all_files)} documents")
    
    for file_path in all_files:
        yield from load_single_document(file_path)