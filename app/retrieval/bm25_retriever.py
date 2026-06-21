from langchain_community.retrievers import BM25Retriever # pyright: ignore[reportMissingImports]

from app.ingestion.pipeline import build_ingestion_pipeline

from langchain_community.retrievers import BM25Retriever # pyright: ignore[reportMissingImports]

# Remove the import for build_ingestion_pipeline




def get_bm25_retriever(chunks):

    bm25_retriever = (
        BM25Retriever.from_documents(chunks)
    )

    bm25_retriever.k = 5

    return bm25_retriever