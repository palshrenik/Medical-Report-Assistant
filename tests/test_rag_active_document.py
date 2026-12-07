from src.retrieval.document_context import (
    select_document,
    get_active_document,
    clear_document_selection
)

import src.generation.rag_pipeline as rag_pipeline


def test_rag_active_document():

    print("\n" + "=" * 70)
    print("RAG ACTIVE DOCUMENT INTEGRATION TEST")
    print("=" * 70)

    # Clear any previous selection
    clear_document_selection()

    # Mock Gemini to avoid API calls during this test
    rag_pipeline.generate_response = lambda prompt: (
        "Mock answer generated successfully."
    )

    # Select MRI report
    select_document("sample_mri_report.pdf")

    print(f"\nSelected document: {get_active_document()}")

    # Ask a question through the complete RAG pipeline
    result = rag_pipeline.answer_question(
        question="Explain the report in simple words",
        top_k=5
    )

    print("\nANSWER:")
    print(result["answer"])

    print("\nACTIVE DOCUMENT:")
    print(result["active_document"])

    print("\nSOURCES:")

    for source in result["sources"]:

        print(
            f"- {source['document_name']} | "
            f"Page {source['page_number']} | "
            f"Chunk: {source['chunk_id']}"
        )

        assert source["document_name"] == "sample_mri_report.pdf"

    # Verify active document
    assert result["active_document"] == "sample_mri_report.pdf"

    # Verify sources exist
    assert len(result["sources"]) > 0

    # Clear selection
    clear_document_selection()

    print("\n" + "=" * 70)
    print("PASS: RAG PIPELINE RESPECTS ACTIVE DOCUMENT")
    print("=" * 70)


if __name__ == "__main__":
    test_rag_active_document()