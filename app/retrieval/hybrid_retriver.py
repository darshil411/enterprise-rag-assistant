from langchain_classic.retrievers import EnsembleRetriever # pyright: ignore[reportMissingImports]
from app.retrieval.retriever import get_dense_retriever
from app.retrieval.bm25_retriever import get_bm25_retriever


def get_hybrid_retriever(chunks):

    dense_retriever = (
        get_dense_retriever()
    )

    sparse_retriever = (
        get_bm25_retriever(chunks)
    )

    hybrid_retriever = EnsembleRetriever(
        retrievers=[
            dense_retriever,
            sparse_retriever
        ],
        weights=[0.7, 0.3]
    )

    return hybrid_retriever