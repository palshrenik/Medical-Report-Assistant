
"""
Run retrieval evaluation for Medical Report Assistant.

Connects:
- Ground-truth evaluation dataset
- Actual search_documents() retrieval function
- Precision@K, Recall@K, MRR, and Hit Rate@K
"""

from src.retrieval.search import search_documents

from tests.evaluation.evaluation_dataset import EVALUATION_DATASET

from tests.evaluation.retrieval_metrics import (
    evaluate_query,
    calculate_average_metrics,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

TOP_K = 3


# ==========================================================
# RESULT NORMALIZATION
# ==========================================================

def normalize_retrieved_results(retrieved_chunks):
    """
    Convert search_documents() results into the format
    expected by retrieval_metrics.py.
    """

    normalized_results = []

    for chunk in retrieved_chunks:

        metadata = chunk.get("metadata", {})

        normalized_results.append({
            "chunk_id": metadata.get("chunk_id"),
            "document_name": metadata.get("document_name"),
            "document_type": metadata.get("document_type"),
            "page_number": metadata.get("page_number"),
            "text": chunk.get("text", ""),
            "retrieval_score": chunk.get("retrieval_score"),
        })

    return normalized_results


# ==========================================================
# EVALUATE SINGLE QUERY
# ==========================================================

def run_single_evaluation(test_case):

    query = test_case["query"]

    document_name = test_case["document_name"]

    relevant_chunk_ids = test_case["expected_relevant_chunks"]

    print("\n" + "-" * 75)
    print(f"Query: {query}")
    print(f"Expected document: {document_name}")
    print(f"Relevant chunk IDs: {relevant_chunk_ids}")
    print("-" * 75)

    # Retrieve actual chunks from Qdrant.
    retrieved_chunks = search_documents(
        query=query,
        top_k=TOP_K,
        document_name=document_name
    )

    # Normalize metadata for metric calculations.
    retrieved_results = normalize_retrieved_results(
        retrieved_chunks
    )

    # Calculate metrics using both document name and chunk ID.
    metrics = evaluate_query(
        retrieved_results=retrieved_results,
        relevant_chunk_ids=relevant_chunk_ids,
        k=TOP_K,
        document_name=document_name
    )

    # Display retrieved results.
    print("\nRetrieved chunks:")

    if not retrieved_results:
        print("No chunks retrieved.")

    for rank, result in enumerate(retrieved_results, start=1):

        print(
            f"\nRank: {rank}"
            f"\nDocument: {result['document_name']}"
            f"\nChunk ID: {result['chunk_id']}"
            f"\nSection: {result['text'].splitlines()[0] if result['text'] else 'Unknown'}"
            f"\nRetrieval Score: {result['retrieval_score']}"
        )

    # Display metrics.
    print("\nMetrics:")

    print(
        f"Precision@{TOP_K}: "
        f"{metrics['precision_at_k']:.3f}"
    )

    print(
        f"Recall@{TOP_K}: "
        f"{metrics['recall_at_k']:.3f}"
    )

    print(
        f"Reciprocal Rank: "
        f"{metrics['reciprocal_rank']:.3f}"
    )

    print(
        f"Hit Rate@{TOP_K}: "
        f"{metrics['hit_rate_at_k']:.3f}"
    )

    return metrics


# ==========================================================
# RUN COMPLETE EVALUATION
# ==========================================================

def run_retrieval_evaluation():

    print("\n" + "=" * 75)
    print("MEDICAL REPORT ASSISTANT")
    print("RETRIEVAL EVALUATION")
    print("=" * 75)

    print(f"\nTotal evaluation queries: {len(EVALUATION_DATASET)}")
    print(f"Retrieval top K: {TOP_K}")

    all_metrics = []

    successful_queries = 0
    failed_queries = 0

    for test_case in EVALUATION_DATASET:

        try:

            metrics = run_single_evaluation(test_case)

            all_metrics.append(metrics)

            successful_queries += 1

        except Exception as error:

            failed_queries += 1

            print("\nEVALUATION ERROR")
            print(f"Query: {test_case['query']}")
            print(f"Error: {error}")

    # Calculate average metrics.
    average_metrics = calculate_average_metrics(all_metrics)

    # ======================================================
    # FINAL SUMMARY
    # ======================================================

    print("\n" + "=" * 75)
    print("FINAL RETRIEVAL EVALUATION SUMMARY")
    print("=" * 75)

    print(f"\nTotal queries: {len(EVALUATION_DATASET)}")
    print(f"Successful evaluations: {successful_queries}")
    print(f"Failed evaluations: {failed_queries}")

    print("\nAverage Metrics:")

    print(
        f"Precision@{TOP_K}: "
        f"{average_metrics['precision_at_k']:.3f}"
    )

    print(
        f"Recall@{TOP_K}: "
        f"{average_metrics['recall_at_k']:.3f}"
    )

    print(
        f"Mean Reciprocal Rank (MRR): "
        f"{average_metrics['mrr']:.3f}"
    )

    print(
        f"Hit Rate@{TOP_K}: "
        f"{average_metrics['hit_rate_at_k']:.3f}"
    )

    print("\n" + "=" * 75)
    print("RETRIEVAL EVALUATION COMPLETED")
    print("=" * 75)


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    run_retrieval_evaluation()
