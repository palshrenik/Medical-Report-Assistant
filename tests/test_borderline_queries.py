from src.retrieval.document_context import clear_document_selection
from src.retrieval.search import search_documents


BORDERLINE_TEST_CASES = [
    {
        "query": "What is artificial intelligence used for in medical diagnosis?",
        "expected_empty": True,
    },
    {
        "query": "What does Python mean in my medical report?",
        "expected_empty": True,
    },
    {
        "query": "How does machine learning help detect diseases?",
        "expected_empty": True,
    },
    {
        "query": "What is the meaning of my diagnosis?",
        "expected_empty": True,
    },
    {
        "query": "Can you explain the technology used in my MRI?",
        "expected_empty": False,
        "expected_types": {"MRI Report"},
    },
    {
        "query": "What does my report say about my condition?",
        "expected_empty": False,
    },
]


def test_borderline_queries():
    clear_document_selection()

    print("=" * 70)
    print("BORDERLINE QUERY TEST")
    print("=" * 70)

    for case in BORDERLINE_TEST_CASES:
        query = case["query"]
        print(f"\nQUERY: {query}")

        results = search_documents(query, top_k=3)

        if case["expected_empty"]:
            assert results == [], (
                f"Expected no results for borderline query '{query}', "
                f"got {len(results)}"
            )
            print("PASS: Correctly returned no results.")
        else:
            assert len(results) > 0, (
                f"Expected results for borderline query '{query}', got none"
            )
            expected_types = case.get("expected_types")
            for result in results:
                metadata = result.get("metadata", {})
                doc_type = metadata.get("document_type")
                print(
                    f"- {metadata.get('document_name')} ({doc_type}) | "
                    f"Section: {result.get('section')}"
                )
                if expected_types:
                    assert doc_type in expected_types, (
                        f"Unexpected document type '{doc_type}' for '{query}'"
                    )
            print("PASS: Retrieved relevant results only.")

    print("\nAll borderline query tests passed!")


if __name__ == "__main__":
    test_borderline_queries()
