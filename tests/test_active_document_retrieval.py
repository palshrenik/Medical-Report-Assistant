from src.retrieval.document_context import (
    select_document,
    get_active_document,
    clear_document_selection,
)

from src.retrieval.search import search_documents


def test_active_document_retrieval():
    print("\n" + "=" * 70)
    print("ACTIVE DOCUMENT RETRIEVAL TEST")
    print("=" * 70)

    # --------------------------------------------------
    # Test 1: Clear any active selection
    # --------------------------------------------------

    clear_document_selection()

    print("\nTEST 1: No active document")

    results_without_selection = search_documents(
        query="Explain the report in simple words",
        top_k=5
    )

    documents_without_selection = {
        result["metadata"]["document_name"]
        for result in results_without_selection
    }

    for document in documents_without_selection:
        print(f"- {document}")

    # --------------------------------------------------
    # Test 2: Select MRI report
    # --------------------------------------------------

    print("\nTEST 2: Select MRI report")

    select_document("sample_mri_report.pdf")

    assert get_active_document() == "sample_mri_report.pdf"

    print(f"Active document: {get_active_document()}")

    # --------------------------------------------------
    # Test 3: Retrieval with active document
    # --------------------------------------------------

    print("\nTEST 3: Search with active MRI document")

    results_with_selection = search_documents(
        query="Explain the report in simple words",
        top_k=5
    )

    for result in results_with_selection:
        document_name = result["metadata"]["document_name"]

        print(
            f"Document: {document_name} | "
            f"Section: {result['section']}"
        )

        assert document_name == "sample_mri_report.pdf", (
            f"Active document filtering failed: {document_name}"
        )

    assert len(results_with_selection) > 0

    # --------------------------------------------------
    # Test 4: Clear selection
    # --------------------------------------------------

    print("\nTEST 4: Clear active document")

    clear_document_selection()

    assert get_active_document() is None

    print("Active document cleared")

    print("\nPASS: Active document controls retrieval!")


if __name__ == "__main__":
    test_active_document_retrieval()
    