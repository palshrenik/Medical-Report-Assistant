from src.retrieval.document_context import clear_document_selection
from src.retrieval.search import search_documents


def test_irrelevant_queries():
    clear_document_selection()

    queries = [
        "What is the capital of France?",
        "Explain Python programming",
        "Who won the FIFA World Cup?",
        "How do I cook pasta?",
        "What is artificial intelligence?",
    ]

    print("\n" + "=" * 70)
    print("IRRELEVANT QUERY RETRIEVAL TEST")
    print("=" * 70)

    for query in queries:
        print(f"\nQUERY: {query}")

        results = search_documents(query=query, top_k=3)

        assert results == [], (
            f"Irrelevant query '{query}' unexpectedly retrieved "
            f"{len(results)} results"
        )
        print("PASS: No results returned.")

    print("\nAll irrelevant query tests passed!")


if __name__ == "__main__":
    test_irrelevant_queries()
