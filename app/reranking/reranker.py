from sentence_transformers import CrossEncoder # pyright: ignore[reportMissingImports]


reranker_model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank_documents(query, documents, top_k=5):

    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    scores = reranker_model.predict(pairs)

    scored_docs = list(zip(documents, scores))

    ranked_docs = sorted(
        scored_docs,
        key=lambda x: x[1],
        reverse=True
    )

    reranked_documents = [
        doc
        for doc, score in ranked_docs[:top_k]
    ]

    return reranked_documents