from src.retrieval.document_context import (
    get_available_documents,
    select_document,
    get_active_document,
    clear_document_selection,
)


def test_document_context():
    print("\n" + "=" * 70)
    print("DOCUMENT CONTEXT TEST")
    print("=" * 70)

    # Test 1: List documents
    print("\nTEST 1: Available documents")

    documents = get_available_documents()

    for document in documents:
        print(f"- {document}")

    assert len(documents) > 0

    # Test 2: Select a document
    print("\nTEST 2: Select MRI document")

    selected = select_document(
        "sample_mri_report.pdf"
    )

    assert selected == "sample_mri_report.pdf"

    print(f"Selected: {selected}")

    # Test 3: Verify active document
    print("\nTEST 3: Verify active document")

    active_document = get_active_document()

    print(f"Active document: {active_document}")

    assert active_document == "sample_mri_report.pdf"

    # Test 4: Reject invalid document
    print("\nTEST 4: Reject nonexistent document")

    try:
        select_document("nonexistent_report.pdf")
        assert False, "Expected ValueError"

    except ValueError as error:
        print(f"Correctly rejected: {error}")

    # Ensure invalid selection did not overwrite valid selection
    assert get_active_document() == "sample_mri_report.pdf"

    # Test 5: Clear selection
    print("\nTEST 5: Clear selection")

    clear_document_selection()

    assert get_active_document() is None

    print("Active document cleared successfully")

    print("\nPASS: All document context tests completed!")


if __name__ == "__main__":
    test_document_context()