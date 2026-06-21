from app.retrieval.hybrid_retriever import ( # pyright: ignore[reportMissingImports]
    get_hybrid_retriever
)

from app.reranking.reranker import (
    rerank_documents
)


def main():

    query = "ERR_CONNECTION_RESET in Kubernetes ingress"

    retriever = get_hybrid_retriever()

    retrieved_docs = retriever.invoke(query)

    print(f"\nRetrieved {len(retrieved_docs)} docs")

    reranked_docs = rerank_documents(
        query=query,
        documents=retrieved_docs,
        top_k=5
    )

    for idx, doc in enumerate(reranked_docs, start=1):

        print(f"\n========== RESULT {idx} ==========\n")

        print(doc.page_content[:500])

        print("\nMetadata:")

        print(doc.metadata)


if __name__ == "__main__":

    main()