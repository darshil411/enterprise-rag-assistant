import os
from pathlib import Path
from dotenv import load_dotenv # pyright: ignore[reportMissingImports]

# Load environment variables FIRST
load_dotenv()

# Base directory...

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Data directories
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# Vector DB directory
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
# Paths for persisted offline state
BM25_INDEX_PATH = BASE_DIR / "chroma_db" / "bm25_index.pkl"
CHUNKS_PATH = BASE_DIR / "chroma_db" / "chunks.pkl"
LEDGER_PATH = BASE_DIR / "chroma_db" / "ledger.json"

# Chunking configuration
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
# Batch size for processing
BATCH_SIZE = 32