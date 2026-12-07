from unittest.mock import patch

import src.generation.rag_pipeline as rag_pipeline
from src.retrieval.document_context import (
    clear_document_selection,
    select_document,
)


def _mock_grounded_llm(prompt):
    """Return a valid cited answer for generation prompts and grounded=true for verifier prompts."""
    if "AVAILABLE SOURCES:" in prompt:
        return '{"grounded": true, "unsupported_claims": []}'
    return "Based on the report context, here is the requested detail [Source 1]."


def test_mri_followup_chain():
    clear_document_selection()
    history = []

    with patch.object(rag_pipeline, "generate_response", side_effect=_mock_grounded_llm):
        q1 = "What abnormalities were found in my MRI report?"
        r1 = rag_pipeline.answer_question(q1, top_k=4, conversation_history=history)
        assert r1["status"] == "success", r1
        assert r1["sources"]
        assert all(s["document_type"] == "MRI Report" for s in r1["sources"])
        history.extend([
            {"role": "user", "content": q1},
            {"role": "assistant", "content": r1["answer"]},
        ])

        q2 = "Explain the first finding"
        r2 = rag_pipeline.answer_question(q2, top_k=4, conversation_history=history)
        assert r2["status"] == "success", r2
        assert r2["sources"]
        assert all(s["document_type"] == "MRI Report" for s in r2["sources"])
        history.extend([
            {"role": "user", "content": q2},
            {"role": "assistant", "content": r2["answer"]},
        ])

        q3 = "Is that finding mentioned in the impression section?"
        r3 = rag_pipeline.answer_question(q3, top_k=4, conversation_history=history)
        assert r3["status"] == "success", r3
        assert r3["sources"]
        assert all(s["document_type"] == "MRI Report" for s in r3["sources"])
        assert "Section: Impression" in r3["sources"][0]["text"]

    print("PASS: Multi-turn MRI follow-up chain preserved MRI context")


def test_mri_to_ct_topic_switch_and_followup():
    clear_document_selection()
    history = []

    with patch.object(rag_pipeline, "generate_response", side_effect=_mock_grounded_llm):
        q1 = "What abnormalities were found in my MRI report?"
        r1 = rag_pipeline.answer_question(q1, top_k=4, conversation_history=history)
        assert r1["status"] == "success"
        assert all(s["document_type"] == "MRI Report" for s in r1["sources"])
        history.extend([
            {"role": "user", "content": q1},
            {"role": "assistant", "content": r1["answer"]},
        ])

        # Topic switch to CT must NOT include MRI chunks
        q2 = "Now tell me about the findings in my CT report."
        r2 = rag_pipeline.answer_question(q2, top_k=4, conversation_history=history)
        assert r2["status"] == "success", r2
        assert r2["sources"]
        assert all(s["document_type"] == "CT Report" for s in r2["sources"]), (
            f"Topic switch leaked non-CT sources: {r2['sources']}"
        )
        history.extend([
            {"role": "user", "content": q2},
            {"role": "assistant", "content": r2["answer"]},
        ])

        # Follow-up after topic switch must stay anchored to CT, not Turn 1 MRI
        q3 = "Does it mention free fluid?"
        r3 = rag_pipeline.answer_question(q3, top_k=4, conversation_history=history)
        assert r3["status"] == "success", r3
        assert r3["sources"]
        assert all(s["document_type"] == "CT Report" for s in r3["sources"]), (
            f"Follow-up after CT switch leaked non-CT sources: {r3['sources']}"
        )
        assert any("free fluid" in s["text"].lower() for s in r3["sources"])

    print("PASS: MRI -> CT topic switch and follow-up stayed strictly on CT Report")


def test_reset_and_no_context_boundaries():
    clear_document_selection()

    for query in [
        "What was the first finding?",
        "Is that finding mentioned in the impression section?",
        "Explain it",
    ]:
        res = rag_pipeline.answer_question(query, top_k=4, conversation_history=[])
        assert res["status"] == "no_information", (
            f"Expected no_information for '{query}' without context, got {res}"
        )
        assert res["sources"] == []

    print("PASS: Reset / no-context vague follow-ups return no_information without guessing")


def test_active_document_with_followup():
    clear_document_selection()
    select_document("sample_mri_report.pdf")

    try:
        with patch.object(rag_pipeline, "generate_response", side_effect=_mock_grounded_llm):
            res = rag_pipeline.answer_question(
                "What does this finding mean?",
                top_k=4,
                conversation_history=[],
            )
            assert res["status"] == "success", res
            assert res["active_document"] == "sample_mri_report.pdf"
            assert res["sources"]
            assert all(
                s["document_name"] == "sample_mri_report.pdf"
                for s in res["sources"]
            )
    finally:
        clear_document_selection()

    print("PASS: Active document supports follow-up and isolates sources")


def test_unrelated_questions_after_medical_turn():
    from src.retrieval.document_context import get_available_documents

    clear_document_selection()
    available = get_available_documents()
    target_doc = (
        "Blood_report_Sample.pdf"
        if "Blood_report_Sample.pdf" in available
        else (available[0] if available else None)
    )
    if target_doc:
        select_document(target_doc)

    history = [
        {"role": "user", "content": "What does the platelet count show?"},
        {"role": "assistant", "content": "Platelet count is 161 10^3/uL [Source 1]."},
    ]

    try:
        for query in [
            "Explain how a binary search algorithm works.",
            "Write a Python program to reverse a string",
        ]:
            res = rag_pipeline.answer_question(
                query,
                top_k=4,
                conversation_history=history,
            )
            assert res["status"] == "no_information", (
                f"Expected no_information for off-topic '{query}', got {res}"
            )
            assert res["sources"] == []
    finally:
        clear_document_selection()

    print("PASS: Off-topic questions after medical turns return no_information without history leakage")


def run_all_tests():
    print("=" * 70)
    print("CONVERSATION ROBUSTNESS SUITE")
    print("=" * 70)

    test_mri_followup_chain()
    test_mri_to_ct_topic_switch_and_followup()
    test_reset_and_no_context_boundaries()
    test_active_document_with_followup()
    test_unrelated_questions_after_medical_turn()

    print("\nAll conversation robustness tests passed!")


if __name__ == "__main__":
    run_all_tests()
