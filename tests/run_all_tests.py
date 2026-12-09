"""
Unified automated test and evaluation runner for Medical Report Assistant.
Runs all deterministic unit, retrieval, conversation, comparison,
document-management, and end-to-end web tests in a single process.
"""

import sys
import unittest

import tests.test_active_document_retrieval as test_active_retrieval
import tests.test_borderline_queries as test_borderline
import tests.test_chunk_validator as test_chunk_validator
import tests.test_conversation_robustness as test_conversation
import tests.test_document_classifier as test_classifier
import tests.test_document_context as test_doc_context
import tests.test_document_filter as test_doc_filter
import tests.test_end_to_end_web as test_e2e_web
import tests.test_irrelevant_queries as test_irrelevant
import tests.test_llm_fallback as test_llm_fallback
import tests.test_multiformat_pipeline as test_multiformat
import tests.test_ocr_error_handling as test_ocr
import tests.test_rag_active_document as test_rag_active
import tests.test_rag_pipeline as test_rag
import tests.test_report_comparison_and_docs as test_cmp_docs
import tests.test_report_relevance as test_report_rel
import tests.test_retrieval as test_retrieval
import tests.test_retrieval_quality as test_quality
import tests.test_retrieval_regression as test_regression
import tests.test_retrieval_variations as test_variations
import tests.test_section_retrieval as test_section
import tests.test_text_cleaner as test_text_cleaner
from src.retrieval.document_context import get_available_documents
from tests.evaluation.evaluation_dataset import EVALUATION_DATASET
from tests.evaluation.retrieval_metrics import calculate_average_metrics
from tests.evaluation.run_retrieval_evaluation import run_single_evaluation

LEGACY_SAMPLE_DOCS = {
    "sample_mri_report.pdf",
    "sample_multipage_report.pdf",
    "sample_scanned_report.pdf",
    "sample_prescription.pdf",
}


def run_unittest_module(module):
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError(
            f"Unittest suite {module.__name__} failed: "
            f"{len(result.failures)} failures, {len(result.errors)} errors"
        )


def run_rag_pipeline_strict():
    rag_tests = [
        test_rag.test_build_context,
        test_rag.test_multiple_sources,
        test_rag.test_document_grouping,
        test_rag.test_document_separation,
        test_rag.test_prompt_safety,
        test_rag.test_multi_document_prompt,
        test_rag.test_build_sources,
        test_rag.test_valid_citations,
        test_rag.test_invalid_citations,
        test_rag.test_missing_citations,
        test_rag.test_empty_question,
        test_rag.test_successful_answer,
        test_rag.test_empty_llm_response,
        test_rag.test_api_failure,
        test_rag.test_generation_exception,
        test_rag.test_retrieval_exception,
        test_rag.test_no_information,
        test_rag.test_invalid_generated_citation,
        test_rag.test_grounded_answer_verification,
        test_rag.test_unsupported_answer_verification,
        test_rag.test_invalid_verifier_response,
        test_rag.test_pipeline_rejects_unsupported_answer,
    ]
    for fn in rag_tests:
        fn()
    print(f"PASS: All {len(rag_tests)} RAG pipeline tests passed!")


def run_retrieval_eval_strict():
    all_metrics = [run_single_evaluation(tc) for tc in EVALUATION_DATASET]
    avg = calculate_average_metrics(all_metrics)
    assert len(all_metrics) == 10, f"Expected 10 evals, got {len(all_metrics)}"
    assert avg["recall_at_k"] == 1.0, f"Recall@3 dropped: {avg}"
    assert avg["mrr"] == 1.0, f"MRR dropped: {avg}"
    assert avg["hit_rate_at_k"] == 1.0, f"Hit Rate@3 dropped: {avg}"
    print(
        "PASS: Retrieval evaluation 10/10 | "
        f"P@3={avg['precision_at_k']:.3f} | "
        f"R@3={avg['recall_at_k']:.3f} | "
        f"MRR={avg['mrr']:.3f} | "
        f"Hit@3={avg['hit_rate_at_k']:.3f}"
    )


def run_uploaded_lab_retrieval():
    test_regression.test_laboratory_and_uploaded_document_queries()
    test_regression.test_missing_information_queries()


def main():
    available_docs = set(get_available_documents())
    has_legacy_corpus = LEGACY_SAMPLE_DOCS.issubset(available_docs)

    suites = [
        ("Document Classifier", lambda: run_unittest_module(test_classifier)),
        ("Text Cleaner", lambda: run_unittest_module(test_text_cleaner)),
        ("Chunk Validator", test_chunk_validator.main),
        ("LLM Groq Fallback", lambda: run_unittest_module(test_llm_fallback)),
        ("RAG Pipeline (22 checks)", run_rag_pipeline_strict),
        ("OCR Gemini Vision Online", test_ocr.test_gemini_vision_ocr_online_success),
        ("OCR Offline Tesseract Fallback", test_ocr.test_gemini_vision_offline_falls_back_to_tesseract),
        ("OCR Empty Text Handling", test_ocr.test_ocr_returns_empty_text),
        ("OCR Error Handling", test_ocr.test_tesseract_error),
        ("Report Relevance", lambda: assert_report_relevance()),
        ("Irrelevant Queries", test_irrelevant.test_irrelevant_queries),
        ("Uploaded Lab & Missing-Info Retrieval", run_uploaded_lab_retrieval),
        ("Document Management", test_cmp_docs.run_all_tests),
        ("Multi-Format Pipeline", lambda: run_unittest_module(test_multiformat)),
        ("End-to-End Web Workflow", test_e2e_web.test_end_to_end_web_workflow),
    ]

    legacy_corpus_suites = [
        ("Document Context (legacy sample PDFs)", test_doc_context.test_document_context),
        ("Document Filter (legacy sample PDFs)", test_doc_filter.test_document_filter),
        ("Active Document Retrieval (legacy sample PDFs)", test_active_retrieval.test_active_document_retrieval),
        ("RAG Active Document (legacy sample PDFs)", test_rag_active.test_rag_active_document),
        ("Retrieval Type & Baseline (legacy sample PDFs)", test_retrieval.run_retrieval_tests),
        ("Borderline Queries (legacy sample PDFs)", test_borderline.test_borderline_queries),
        ("Retrieval Regression (legacy sample PDFs)", test_regression.run_all_tests),
        ("Conversation Robustness (legacy sample PDFs)", test_conversation.run_all_tests),
        ("Retrieval Quality (legacy sample PDFs)", test_quality.run_retrieval_quality_tests),
        ("Retrieval Variations (legacy sample PDFs)", test_variations.run_tests),
        ("Section Retrieval (legacy sample PDFs)", test_section.run_tests),
        ("Retrieval Evaluation (10 queries, legacy sample PDFs)", run_retrieval_eval_strict),
    ]

    if has_legacy_corpus:
        suites.extend(legacy_corpus_suites)

    passed = 0
    failed = []
    skipped = 0 if has_legacy_corpus else len(legacy_corpus_suites)

    print("=" * 75)
    print("MEDICAL REPORT ASSISTANT — COMPLETE AUTOMATED SUITE")
    print("=" * 75)

    for name, runner in suites:
        print(f"\n>>> Running: {name}")
        try:
            runner()
            passed += 1
        except Exception as error:
            failed.append((name, str(error)))
            print(f"FAIL [{name}]: {error}")

    if skipped:
        print(
            f"\n>>> Skipped {skipped} legacy-corpus suites "
            "(optional sample PDFs not indexed in Qdrant)."
        )

    print("\n" + "=" * 75)
    print(
        f"FINAL SUITE SUMMARY: {passed}/{len(suites)} active suites passed"
        + (f" ({skipped} optional legacy suites skipped)" if skipped else "")
    )
    print("=" * 75)

    if failed:
        for name, err in failed:
            print(f"- {name}: {err}")
        sys.exit(1)


def assert_report_relevance():
    assert test_report_rel.passed == len(test_report_rel.test_cases), (
        f"Report relevance failed: {test_report_rel.passed}/{len(test_report_rel.test_cases)}"
    )
    print(f"PASS: Report relevance {test_report_rel.passed}/{len(test_report_rel.test_cases)}")


if __name__ == "__main__":
    main()
