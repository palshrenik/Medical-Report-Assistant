
from unittest.mock import patch

from src.generation.rag_pipeline import (
    build_context,
    create_prompt,
    answer_question,
    build_sources,
    group_chunks_by_document,
    validate_citations
)


# ==========================================================
# TEST DATA
# ==========================================================

SAMPLE_CHUNKS = [
    {
        "text": "Mild degenerative changes of the lumbar spine.",
        "metadata": {
            "document_name": "sample_mri_report.pdf",
            "document_type": "MRI Report",
            "page_number": 1,
            "chunk_id": "chunk_1"
        }
    }
]


MULTIPLE_DOCUMENT_CHUNKS = [
    SAMPLE_CHUNKS[0],
    {
        "text": "No significant acute abnormality detected.",
        "metadata": {
            "document_name": "sample_ct_report.pdf",
            "document_type": "CT Report",
            "page_number": 2,
            "chunk_id": "chunk_2"
        }
    },
    {
        "text": "No significant spinal canal stenosis.",
        "metadata": {
            "document_name": "sample_mri_report.pdf",
            "document_type": "MRI Report",
            "page_number": 2,
            "chunk_id": "chunk_3"
        }
    }
]


# ==========================================================
# CONTEXT TEST
# ==========================================================

def test_build_context():

    context = build_context(SAMPLE_CHUNKS)

    assert "[Source 1]" in context
    assert "sample_mri_report.pdf" in context
    assert "MRI Report" in context
    assert "Page: 1" in context
    assert "chunk_1" in context
    assert "Mild degenerative changes" in context

    print("PASS: Context generation")


# ==========================================================
# MULTIPLE SOURCE TEST
# ==========================================================

def test_multiple_sources():

    context = build_context(MULTIPLE_DOCUMENT_CHUNKS)

    assert "[Source 1]" in context
    assert "[Source 2]" in context
    assert "[Source 3]" in context

    assert "sample_mri_report.pdf" in context
    assert "sample_ct_report.pdf" in context

    assert "Page: 1" in context
    assert "Page: 2" in context

    print("PASS: Multiple source generation")


# ==========================================================
# DOCUMENT GROUPING TEST
# ==========================================================

def test_document_grouping():

    groups = group_chunks_by_document(
        MULTIPLE_DOCUMENT_CHUNKS
    )

    assert len(groups) == 2

    mri_key = (
        "sample_mri_report.pdf",
        "MRI Report"
    )

    ct_key = (
        "sample_ct_report.pdf",
        "CT Report"
    )

    assert mri_key in groups
    assert ct_key in groups

    assert len(groups[mri_key]) == 2
    assert len(groups[ct_key]) == 1

    print("PASS: Document grouping")


# ==========================================================
# DOCUMENT SEPARATION TEST
# ==========================================================

def test_document_separation():

    context = build_context(
        MULTIPLE_DOCUMENT_CHUNKS
    )

    mri_position = context.index(
        "DOCUMENT GROUP 1"
    )

    ct_position = context.index(
        "DOCUMENT GROUP 2"
    )

    assert mri_position < ct_position

    assert "DOCUMENT GROUP 1" in context
    assert "DOCUMENT GROUP 2" in context

    assert context.count("DOCUMENT GROUP") == 2

    print("PASS: Document separation")


# ==========================================================
# PROMPT SAFETY TEST
# ==========================================================

def test_prompt_safety():

    context = "MRI report: Mild degenerative changes."

    prompt = create_prompt(
        question="Explain my MRI report.",
        context=context
    )

    assert "Never invent" in prompt
    assert "Do not diagnose" in prompt
    assert "Do not recommend medications" in prompt
    assert "qualified healthcare professional" in prompt
    assert context in prompt

    print("PASS: Prompt safety rules")


# ==========================================================
# MULTI-DOCUMENT PROMPT TEST
# ==========================================================

def test_multi_document_prompt():

    context = build_context(
        MULTIPLE_DOCUMENT_CHUNKS
    )

    prompt = create_prompt(
        question="Explain the findings.",
        context=context
    )

    assert "Never assume that different documents belong to the same patient" in prompt

    assert "DOCUMENT GROUP 1" in prompt
    assert "DOCUMENT GROUP 2" in prompt

    print("PASS: Multi-document prompt rules")


# ==========================================================
# SOURCE GENERATION TEST
# ==========================================================

def test_build_sources():

    sources = build_sources(
        MULTIPLE_DOCUMENT_CHUNKS
    )

    assert len(sources) == 3

    # Source numbers must follow the same grouped order as build_context().
    assert sources[0]["source_number"] == 1
    assert sources[1]["source_number"] == 2
    assert sources[2]["source_number"] == 3

    # First document group: MRI report
    assert sources[0]["document_name"] == "sample_mri_report.pdf"
    assert sources[0]["document_type"] == "MRI Report"
    assert sources[0]["chunk_id"] == "chunk_1"

    # Second chunk in the MRI document group
    assert sources[1]["document_name"] == "sample_mri_report.pdf"
    assert sources[1]["document_type"] == "MRI Report"
    assert sources[1]["chunk_id"] == "chunk_3"

    # Second document group: CT report
    assert sources[2]["document_name"] == "sample_ct_report.pdf"
    assert sources[2]["document_type"] == "CT Report"
    assert sources[2]["chunk_id"] == "chunk_2"

    print("PASS: Source metadata generation")


# ==========================================================
# VALID CITATION TEST
# ==========================================================

def test_valid_citations():

    from src.generation.rag_pipeline import normalize_citations

    sources = build_sources(SAMPLE_CHUNKS)

    answer = (
        "The report mentions mild degenerative changes "
        "of the lumbar spine. [Source 1]"
    )

    assert validate_citations(answer, sources) is True

    fullwidth_answer = normalize_citations(
        "Haemoglobin is 11.7 gm/dL【Source 1】."
    )
    assert fullwidth_answer == "Haemoglobin is 11.7 gm/dL[Source 1]."
    assert validate_citations(fullwidth_answer, sources) is True

    print("PASS: Valid citation")


# ==========================================================
# INVALID CITATION TEST
# ==========================================================

def test_invalid_citations():

    sources = build_sources(SAMPLE_CHUNKS)

    answer = (
        "The report mentions an abnormality. [Source 5]"
    )

    assert validate_citations(answer, sources) is False

    print("PASS: Invalid citation detection")


# ==========================================================
# MISSING CITATION TEST
# ==========================================================

def test_missing_citations():

    sources = build_sources(SAMPLE_CHUNKS)

    answer = "The report mentions mild degenerative changes."

    assert validate_citations(answer, sources) is False

    not_found_answer = (
        "I couldn't find this information in the provided report context."
    )
    assert validate_citations(not_found_answer, sources) is True

    print("PASS: Missing citation detection")


# ==========================================================
# EMPTY QUESTION TEST
# ==========================================================

def test_empty_question():

    result = answer_question("")

    assert result["answer"] == "Please enter a question."
    assert result["sources"] == []
    assert result["status"] == "invalid_input"

    print("PASS: Empty question handling")


# ==========================================================
# SUCCESSFUL ANSWER TEST
# ==========================================================

@patch("src.generation.rag_pipeline.generate_response")
@patch("src.generation.rag_pipeline.search_documents")
@patch("src.generation.rag_pipeline.get_active_document")
def test_successful_answer(
    mock_active_document,
    mock_search,
    mock_generate
):

    mock_active_document.return_value = "sample_mri_report.pdf"

    mock_search.return_value = SAMPLE_CHUNKS

    mock_generate.side_effect = [
        (
            "The report mentions mild degenerative changes "
            "of the lumbar spine. [Source 1]"
        ),
        '{"grounded": true, "unsupported_claims": []}'
    ]

    result = answer_question(
        "What does my MRI report say?"
    )

    assert result["status"] == "success"
    assert "[Source 1]" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["active_document"] == "sample_mri_report.pdf"

    print("PASS: Successful answer generation")


# ==========================================================
# EMPTY LLM RESPONSE TEST
# ==========================================================

@patch("src.generation.rag_pipeline.generate_response")
@patch("src.generation.rag_pipeline.search_documents")
@patch("src.generation.rag_pipeline.get_active_document")
def test_empty_llm_response(
    mock_active_document,
    mock_search,
    mock_generate
):

    mock_active_document.return_value = None
    mock_search.return_value = SAMPLE_CHUNKS
    mock_generate.return_value = ""

    result = answer_question(
        "What does my MRI report say?"
    )

    assert result["status"] == "generation_error"
    assert result["sources"]

    print("PASS: Empty LLM response handling")


# ==========================================================
# API FAILURE TEST
# ==========================================================

@patch("src.generation.rag_pipeline.generate_response")
@patch("src.generation.rag_pipeline.search_documents")
@patch("src.generation.rag_pipeline.get_active_document")
def test_api_failure(
    mock_active_document,
    mock_search,
    mock_generate
):

    mock_active_document.return_value = None
    mock_search.return_value = SAMPLE_CHUNKS

    mock_generate.return_value = (
        "Sorry, both AI models are currently unavailable. "
        "Please try again later."
    )

    result = answer_question(
        "What does my MRI report say?"
    )

    assert result["status"] == "generation_error"

    print("PASS: API failure handling")


# ==========================================================
# GENERATION EXCEPTION TEST
# ==========================================================

@patch("src.generation.rag_pipeline.generate_response")
@patch("src.generation.rag_pipeline.search_documents")
@patch("src.generation.rag_pipeline.get_active_document")
def test_generation_exception(
    mock_active_document,
    mock_search,
    mock_generate
):

    mock_active_document.return_value = None
    mock_search.return_value = SAMPLE_CHUNKS

    mock_generate.side_effect = Exception(
        "Simulated API failure"
    )

    result = answer_question(
        "What does my MRI report say?"
    )

    assert result["status"] == "generation_error"

    print("PASS: Generation exception handling")


# ==========================================================
# RETRIEVAL EXCEPTION TEST
# ==========================================================

@patch("src.generation.rag_pipeline.search_documents")
@patch("src.generation.rag_pipeline.get_active_document")
def test_retrieval_exception(
    mock_active_document,
    mock_search
):

    mock_active_document.return_value = None

    mock_search.side_effect = Exception(
        "Simulated retrieval failure"
    )

    result = answer_question(
        "What does my MRI report say?"
    )

    assert result["status"] == "retrieval_error"
    assert result["sources"] == []

    print("PASS: Retrieval exception handling")


# ==========================================================
# NO INFORMATION TEST
# ==========================================================

@patch("src.generation.rag_pipeline.search_documents")
@patch("src.generation.rag_pipeline.get_active_document")
def test_no_information(
    mock_active_document,
    mock_search
):

    mock_active_document.return_value = None
    mock_search.return_value = []

    result = answer_question(
        "What does my MRI report say?"
    )

    assert result["status"] == "no_information"
    assert result["sources"] == []

    print("PASS: No information handling")


# ==========================================================
# INVALID GENERATED CITATION TEST
# ==========================================================

@patch("src.generation.rag_pipeline.generate_response")
@patch("src.generation.rag_pipeline.search_documents")
@patch("src.generation.rag_pipeline.get_active_document")
def test_invalid_generated_citation(
    mock_active_document,
    mock_search,
    mock_generate
):

    mock_active_document.return_value = None
    mock_search.return_value = SAMPLE_CHUNKS

    mock_generate.return_value = (
        "The report mentions an abnormality. [Source 9]"
    )

    result = answer_question(
        "What does my MRI report say?"
    )

    assert result["status"] == "citation_error"
    assert result["sources"]

    print("PASS: Invalid generated citation handling")


# ==========================================================
# SEMANTIC GROUNDING VERIFIER TESTS
# ==========================================================

@patch("src.generation.rag_pipeline.generate_response")
def test_grounded_answer_verification(mock_generate):

    from src.generation.rag_pipeline import verify_answer_grounding

    mock_generate.return_value = (
        '{"grounded": true, "unsupported_claims": []}'
    )

    sources = build_sources(SAMPLE_CHUNKS)

    answer = (
        "The report mentions mild degenerative changes "
        "of the lumbar spine. [Source 1]"
    )

    assert verify_answer_grounding(answer, sources) is True

    print("PASS: Supported answer grounding verification")


@patch("src.generation.rag_pipeline.generate_response")
def test_unsupported_answer_verification(mock_generate):

    from src.generation.rag_pipeline import verify_answer_grounding

    mock_generate.return_value = (
        '{"grounded": false, '
        '"unsupported_claims": ["The report states a fracture."]}'
    )

    sources = build_sources(SAMPLE_CHUNKS)

    answer = (
        "The report states that a fracture is present. [Source 1]"
    )

    assert verify_answer_grounding(answer, sources) is False

    print("PASS: Unsupported claim detection")


@patch("src.generation.rag_pipeline.generate_response")
def test_invalid_verifier_response(mock_generate):

    from src.generation.rag_pipeline import verify_answer_grounding

    mock_generate.return_value = "This answer looks correct."

    sources = build_sources(SAMPLE_CHUNKS)

    answer = (
        "The report mentions mild degenerative changes. [Source 1]"
    )

    assert verify_answer_grounding(answer, sources) is False

    print("PASS: Invalid verifier response rejected")


@patch("src.generation.rag_pipeline.generate_response")
@patch("src.generation.rag_pipeline.search_documents")
@patch("src.generation.rag_pipeline.get_active_document")
def test_pipeline_rejects_unsupported_answer(
    mock_active_document,
    mock_search,
    mock_generate
):

    from src.generation.rag_pipeline import GROUNDING_ERROR_MESSAGE

    mock_active_document.return_value = None
    mock_search.return_value = SAMPLE_CHUNKS

    mock_generate.side_effect = [
        "The report confirms a fracture. [Source 1]",
        (
            '{"grounded": false, '
            '"unsupported_claims": ["Fracture is not in the source."]}'
        )
    ]

    result = answer_question("What does my MRI report say?")

    assert result["status"] == "grounding_error"
    assert result["answer"] == GROUNDING_ERROR_MESSAGE
    assert result["sources"]

    print("PASS: Pipeline rejects unsupported generated claims")


# ==========================================================
# TEST RUNNER
# ==========================================================

def run_tests():

    print("=" * 60)
    print("RAG PIPELINE TESTS")
    print("=" * 60)

    tests = [
        test_build_context,
        test_multiple_sources,
        test_document_grouping,
        test_document_separation,
        test_prompt_safety,
        test_multi_document_prompt,
        test_build_sources,
        test_valid_citations,
        test_invalid_citations,
        test_missing_citations,
        test_empty_question,
        test_successful_answer,
        test_empty_llm_response,
        test_api_failure,
        test_generation_exception,
        test_retrieval_exception,
        test_no_information,
        test_invalid_generated_citation,
        test_grounded_answer_verification,
        test_unsupported_answer_verification,
        test_invalid_verifier_response,
        test_pipeline_rejects_unsupported_answer
    ]

    passed = 0

    for test in tests:

        try:

            test()
            passed += 1

        except AssertionError as error:

            print(f"FAIL: {test.__name__}")
            print(error)

        except Exception as error:

            print(f"ERROR: {test.__name__}")
            print(error)

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(tests) - passed}")

    if passed == len(tests):

        print("\nAll RAG pipeline tests passed!")

    else:

        print("\nSome tests failed.")


if __name__ == "__main__":
    run_tests()
