from src.retrieval.search import search_documents


def test_document_filter():
    query = "What does my report say overall?"

    print("\n" + "=" * 70)
    print("DOCUMENT FILTER TEST")
    print("=" * 70)

    # --------------------------------------------------
    # Test 1: Search all documents
    # --------------------------------------------------

    print("\nTEST 1: Search across all documents")

    all_results = search_documents(
        query=query,
        top_k=5
    )

    for result in all_results:
        print(
            f"Document: {result['metadata'].get('document_name')}"
        )

    # --------------------------------------------------
    # Test 2: Search only the MRI document
    # --------------------------------------------------

    print("\nTEST 2: Search only sample_mri_report.pdf")

    mri_results = search_documents(
        query=query,
        top_k=5,
        document_name="sample_mri_report.pdf"
    )

    for result in mri_results:
        print(
            f"Document: {result['metadata'].get('document_name')}"
        )

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    assert len(mri_results) > 0, "No MRI results returned"

    for result in mri_results:
        document_name = result["metadata"].get("document_name")

        assert document_name == "sample_mri_report.pdf", (
            f"Wrong document returned: {document_name}"
        )

    print("\nPASS: Document filtering works correctly!")


if __name__ == "__main__":
    test_document_filter()