def calculate_mrr(retrieved_sources: list[str], expected_source: str) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR) for a single query.
    1 / rank of the first relevant document, or 0 if not found.
    """
    for idx, source in enumerate(retrieved_sources):
        if source == expected_source:
            return 1.0 / (idx + 1)
    return 0.0


def calculate_precision_at_k(retrieved_sources: list[str], expected_source: str, k: int = 5) -> float:
    """
    Calculate Precision@K. Since there's only 1 ground truth source, 
    precision is 1/k if the document is in the top k, else 0.
    """
    top_k = retrieved_sources[:k]
    if expected_source in top_k:
        return 1.0 / k
    return 0.0


def calculate_recall_at_k(retrieved_sources: list[str], expected_source: str, k: int = 5) -> float:
    """
    Calculate Recall@K. 1 if the expected source is in the top k, else 0.
    """
    top_k = retrieved_sources[:k]
    if expected_source in top_k:
        return 1.0
    return 0.0
