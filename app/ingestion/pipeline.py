import os
import json
import pickle
from pathlib import Path

from app.ingestion.loader import load_documents, load_single_document
from app.ingestion.splitter import split_documents
from app.config.settings import RAW_DATA_DIR, LEDGER_PATH, CHUNKS_PATH, BM25_INDEX_PATH
from app.utils.logger import logger
from app.utils.hash_utils import get_file_md5
from app.retrieval.bm25_retriever import get_bm25_retriever


def build_ingestion_pipeline():
    logger.info("Starting offline ingestion pipeline")
    documents = list(load_documents(RAW_DATA_DIR))
    chunks = split_documents(documents)
    
    # Check/Init Ledger
    ledger = {}
    for doc_file in RAW_DATA_DIR.iterdir():
        if doc_file.is_file() and doc_file.suffix.lower() in [".pdf", ".docx", ".doc", ".pptx", ".ppt", ".html", ".htm"]:
            ledger[doc_file.name] = get_file_md5(doc_file)
        
    os.makedirs(LEDGER_PATH.parent, exist_ok=True)
    with open(LEDGER_PATH, "w") as f:
        json.dump(ledger, f)

    for idx, chunk in enumerate(chunks):
        source = chunk.metadata.get("source_file", "unknown")
        page = chunk.metadata.get("page", "0")
        chunk_id = f"{source}_p{page}_c{idx}"
        chunk.metadata["chunk_id"] = chunk_id
        chunk.metadata["chunk_index"] = idx

    logger.info("Metadata enrichment completed")
    return chunks

def load_ledger() -> dict:
    if LEDGER_PATH.exists():
        with open(LEDGER_PATH, "r") as f:
            return json.load(f)
    return {}

def save_ledger(ledger: dict):
    os.makedirs(LEDGER_PATH.parent, exist_ok=True)
    with open(LEDGER_PATH, "w") as f:
        json.dump(ledger, f)

def run_incremental_ingestion(files: list[Path], retrieval_service) -> tuple[bool, str]:
    """
    Returns (success, message).
    """
    logger.info("Starting incremental ingestion...")
    ledger = load_ledger()
    
    new_files_to_process = []
    for file_path in files:
        file_hash = get_file_md5(file_path)
        if file_path.name in ledger and ledger[file_path.name] == file_hash:
            logger.info(f"Skipping {file_path.name}, already ingested with same hash.")
            continue
        new_files_to_process.append(file_path)
        ledger[file_path.name] = file_hash
        
    if not new_files_to_process:
        return False, "No new or modified files to ingest."
        
    # 1. Load & Split New Documents
    new_documents = []
    for pdf_file in new_files_to_process:
        new_documents.extend(list(load_single_document(file_path)))
        
    new_chunks = split_documents(new_documents)
    
    # 2. Enrich Metadata
    current_idx_offset = len(retrieval_service.chunks)
    for idx, chunk in enumerate(new_chunks):
        source = chunk.metadata.get("source_file", "unknown")
        page = chunk.metadata.get("page", "0")
        chunk_index = current_idx_offset + idx
        chunk.metadata["chunk_id"] = f"{source}_p{page}_c{chunk_index}"
        chunk.metadata["chunk_index"] = chunk_index
        
    # 3. Append to Vector DB
    retrieval_service.dense_retriever.vectorstore.add_documents(new_chunks)
    
    # 4. Merge old and new chunks for BM25
    updated_chunks = retrieval_service.chunks + new_chunks
    retrieval_service.chunks = updated_chunks
    
    # 5. Rebuild BM25 Index over entire corpus
    retrieval_service.bm25_retriever = get_bm25_retriever(updated_chunks)
    
    # 6. Save updated artifacts to disk
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(updated_chunks, f)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(retrieval_service.bm25_retriever, f)
    save_ledger(ledger)
    
    return True, f"Successfully ingested {len(new_files_to_process)} file(s) and generated {len(new_chunks)} new chunks."