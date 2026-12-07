
"""
Retrieval evaluation metrics for Medical Report Assistant.

Metrics:
1. Precision@K
2. Recall@K
3. Mean Reciprocal Rank (MRR)
4. Hit Rate@K

A lower retrieval_score means a better-ranked result.

Relevance is determined using both document_name and chunk_id
when a document name is supplied.
"""


def _get_chunk_id(result):
    """Extract chunk_id from a retrieved result."""
    return result.get("chunk_id")


def _get_document_name(result):
    """Extract document_name from a retrieved result."""
    return result.get("document_name")


def _is_relevant_result(
    result,
    relevant_chunk_ids,
    document_name=None
):
    """
    Check whether a retrieved result is relevant.

    If document_name is supplied, both document_name and chunk_id
    must match.
    """

    if _get_chunk_id(result) not in relevant_chunk_ids:
        return False

    if document_name is not None:
        return _get_document_name(result) == document_name

    return True


def _get_relevant_results(
    retrieved_results,
    relevant_chunk_ids,
    document_name=None
):
    """Return retrieved results that match the ground truth."""

    relevant_ids = set(relevant_chunk_ids)

    return [
        result
        for result in retrieved_results
        if _is_relevant_result(
            result,
            relevant_ids,
            document_name
        )
    ]


def precision_at_k(
    retrieved_results,
    relevant_chunk_ids,
    k=3,
    document_name=None
):
    """
    Precision@K = Relevant results in top K / K.
    """

    if k <= 0:
        raise ValueError("k must be greater than 0.")

    if not relevant_chunk_ids:
        return 0.0

    top_results = retrieved_results[:k]

    relevant_results = _get_relevant_results(
        top_results,
        relevant_chunk_ids,
        document_name
    )

    return len(relevant_results) / k


def recall_at_k(
    retrieved_results,
    relevant_chunk_ids,
    k=3,
    document_name=None
):
    """
    Recall@K = Relevant results in top K / Total relevant chunks.
    """

    if k <= 0:
        raise ValueError("k must be greater than 0.")

    relevant_ids = set(relevant_chunk_ids)

    if not relevant_ids:
        return 0.0

    top_results = retrieved_results[:k]

    relevant_results = _get_relevant_results(
        top_results,
        relevant_ids,
        document_name
    )

    return len(relevant_results) / len(relevant_ids)


def reciprocal_rank(
    retrieved_results,
    relevant_chunk_ids,
    document_name=None
):
    """
    Reciprocal Rank = 1 / Rank of first relevant result.

    Returns 0 if no relevant result is retrieved.
    """

    relevant_ids = set(relevant_chunk_ids)

    if not relevant_ids:
        return 0.0

    for rank, result in enumerate(retrieved_results, start=1):

        if _is_relevant_result(
            result,
            relevant_ids,
            document_name
        ):
            return 1.0 / rank

    return 0.0


def hit_rate_at_k(
    retrieved_results,
    relevant_chunk_ids,
    k=3,
    document_name=None
):
    """
    Hit Rate@K = 1 if at least one relevant result appears in top K.
    """

    if k <= 0:
        raise ValueError("k must be greater than 0.")

    if not relevant_chunk_ids:
        return 0.0

    top_results = retrieved_results[:k]

    relevant_results = _get_relevant_results(
        top_results,
        relevant_chunk_ids,
        document_name
    )

    return 1.0 if relevant_results else 0.0


def evaluate_query(
    retrieved_results,
    relevant_chunk_ids,
    k=3,
    document_name=None
):
    """Calculate all retrieval metrics for a single query."""

    return {
        "precision_at_k": precision_at_k(
            retrieved_results,
            relevant_chunk_ids,
            k,
            document_name
        ),

        "recall_at_k": recall_at_k(
            retrieved_results,
            relevant_chunk_ids,
            k,
            document_name
        ),

        "reciprocal_rank": reciprocal_rank(
            retrieved_results,
            relevant_chunk_ids,
            document_name
        ),

        "hit_rate_at_k": hit_rate_at_k(
            retrieved_results,
            relevant_chunk_ids,
            k,
            document_name
        ),
    }


def calculate_average_metrics(query_results):
    """Calculate average metrics across multiple evaluated queries."""

    if not query_results:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "hit_rate_at_k": 0.0,
        }

    total_queries = len(query_results)

    return {
        "precision_at_k": sum(
            result["precision_at_k"]
            for result in query_results
        ) / total_queries,

        "recall_at_k": sum(
            result["recall_at_k"]
            for result in query_results
        ) / total_queries,

        "mrr": sum(
            result["reciprocal_rank"]
            for result in query_results
        ) / total_queries,

        "hit_rate_at_k": sum(
            result["hit_rate_at_k"]
            for result in query_results
        ) / total_queries,
    }
