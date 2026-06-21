import os
from pathlib import Path
from dotenv import load_dotenv # pyright: ignore[reportMissingImports]

# Load environment variables FIRST
load_dotenv()

import pickle
from app.config.settings import BM25_INDEX_PATH, CHUNKS_PATH
from app.ingestion.pipeline import build_ingestion_pipeline
from app.retrieval.vectorstore import get_vectorstore
from app.retrieval.bm25_retriever import get_bm25_retriever

def main():
    print("\n[1] Starting offline ingestion pipeline...")
    chunks = build_ingestion_pipeline()
    print(f"Generated {len(chunks)} chunks.")

    print("\n[2] Saving dense vectors to ChromaDB...")
    vectorstore = get_vectorstore()
    # Add documents to Chroma (this persists automatically based on your settings)
    vectorstore.add_documents(chunks) 

    print("\n[3] Building and saving BM25 Index & Chunks...")
    # Generate the BM25 retriever
    bm25_retriever = get_bm25_retriever(chunks)
    
    # Save the BM25 object and the chunks to disk
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25_retriever, f)
        
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print("\n✅ Offline Indexing completed successfully. Safe to run main.py now.")

if __name__ == "__main__":
    main()