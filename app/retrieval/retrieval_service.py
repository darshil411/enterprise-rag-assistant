import pickle
import time
from app.config.settings import BM25_INDEX_PATH, CHUNKS_PATH
from app.retrieval.retriever import get_dense_retriever # pyright: ignore[reportMissingImports]
from langchain_classic.retrievers import EnsembleRetriever # pyright: ignore[reportMissingImports]

class RetrievalService:
    def __init__(self):
        print("\nInitializing retrieval service (Loading from disk)...")
        start_time = time.time()

        # 1. Load Chunks
        with open(CHUNKS_PATH, "rb") as f:
            self.chunks = pickle.load(f)

        # 2. Load Sparse Retriever (BM25)
        with open(BM25_INDEX_PATH, "rb") as f:
            self.bm25_retriever = pickle.load(f)

        # 3. Load Dense Retriever (Chroma)
        self.dense_retriever = get_dense_retriever()

        # 4. Create Hybrid Retriever
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[self.dense_retriever, self.bm25_retriever],
            weights=[0.7, 0.3]
        )

        print(f"✅ Retrieval service ready in {time.time() - start_time:.2f} seconds!")