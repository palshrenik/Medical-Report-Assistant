from src.retrieval.document_context import clear_document_selection
from src.retrieval.search import search_documents


def test_explicit_document_type_targeting():
    clear_document_selection()

    # 1. Explicit MRI query -> MRI chunks only
    mri_results = search_documents(
        "What abnormalities were found in my MRI report?",
        top_k=4,
    )
    assert mri_results, "Expected MRI results"
    assert all(
        r["metadata"].get("document_type") == "MRI Report"
        for r in mri_results
    ), f"Non-MRI chunk returned for MRI query: {mri_results}"
    print("PASS: Explicit MRI query targets MRI Report only")

    # 2. Explicit CT query -> CT chunks only, no MRI leakage
    ct_results = search_documents(
        "Now tell me about the findings in my CT report.",
        top_k=4,
    )
    assert ct_results, "Expected CT results"
    assert all(
        r["metadata"].get("document_type") == "CT Report"
        for r in ct_results
    ), f"Non-CT chunk returned for CT query: {ct_results}"
    print("PASS: Explicit CT query targets CT Report only")

    # 3. CT free-fluid query -> Additional Findings ranked first
    fluid_results = search_documents(
        "Does the CT report mention free fluid?",
        top_k=3,
    )
    assert fluid_results, "Expected CT free fluid results"
    assert fluid_results[0]["metadata"].get("document_type") == "CT Report"
    assert fluid_results[0].get("section") == "Additional Findings"
    print("PASS: CT free-fluid query ranks Additional Findings first")

    # 4. Explicit comparison query -> both MRI and CT retrieved
    compare_results = search_documents(
        "Compare my MRI and CT reports.",
        top_k=4,
    )
    retrieved_types = {
        r["metadata"].get("document_type")
        for r in compare_results
    }
    assert {"MRI Report", "CT Report"}.issubset(retrieved_types), (
        f"Expected both MRI and CT in comparison, got {retrieved_types}"
    )
    print("PASS: Comparison query retrieves both MRI and CT reports")

    # 5. Prescription advice query -> Prescription Advice section (not Advice doc type)
    advice_results = search_documents(
        "What advice is given in my prescription?",
        top_k=3,
    )
    assert advice_results, "Expected Prescription advice results"
    assert advice_results[0]["metadata"].get("document_type") == "Prescription"
    assert advice_results[0].get("section") == "Advice"
    print("PASS: Prescription advice query retrieves Prescription Advice section")


def test_missing_information_queries():
    clear_document_selection()

    missing_queries = [
        "What is my blood group?",
        "What is the patient's date of birth?",
        "What is my height and weight?",
        "When was the hospital admission date?",
    ]

    for query in missing_queries:
        results = search_documents(query, top_k=3)
        assert results == [], (
            f"Missing-info query '{query}' should return 0 chunks, got {results}"
        )
        print(f"PASS: Missing-info query returned 0 chunks: {query}")


def test_typo_tolerant_queries():
    clear_document_selection()

    typo_cases = [
        (
            "What is in the imression section of my MRI report?",
            "MRI Report",
            "Impression",
        ),
        (
            "Does the CT report mention free flud?",
            "CT Report",
            "Additional Findings",
        ),
        (
            "What abnormalties were found in my MRI report?",
            "MRI Report",
            "Findings",
        ),
        (
            "What medcines are listed in my prescription?",
            "Prescription",
            "Prescription",
        ),
    ]

    for query, expected_type, expected_section in typo_cases:
        results = search_documents(query, top_k=3)
        assert results, f"No results for typo query: {query}"
        top = results[0]
        assert top["metadata"].get("document_type") == expected_type, (
            f"Typo query '{query}' returned wrong type {top['metadata']}"
        )
        assert top.get("section") == expected_section, (
            f"Typo query '{query}' returned section '{top.get('section')}', "
            f"expected '{expected_section}'"
        )
        print(f"PASS: Typo query handled: {query}")


def test_laboratory_and_uploaded_document_queries():
    from src.retrieval.document_context import (
        get_available_documents,
        select_document,
    )

    clear_document_selection()
    if "Blood_report_Sample.pdf" not in get_available_documents():
        print("SKIP: Blood_report_Sample.pdf not indexed")
        return

    lab_queries = [
        "Is my haemoglobin level normal?",
        "Why is my haemoglobin level below the normal range?",
        "Is my RBC count normal?",
        "What is my platelet count?",
        "Who is the consulting doctor?",
    ]

    for query in lab_queries:
        results = search_documents(query, top_k=3)
        assert results, f"Expected results for '{query}' across all reports"
        assert any(
            r["metadata"].get("document_name") == "Blood_report_Sample.pdf"
            for r in results
        ), f"Expected Blood_report_Sample.pdf for '{query}', got {results}"

    try:
        select_document("Blood_report_Sample.pdf")
        for query in lab_queries:
            results = search_documents(query, top_k=3)
            assert results, f"Expected results for active-doc query '{query}'"
            assert all(
                r["metadata"].get("document_name") == "Blood_report_Sample.pdf"
                for r in results
            ), f"Unexpected document for active-doc query '{query}': {results}"
    finally:
        clear_document_selection()

    if "Blood_report_2.pdf" in get_available_documents():
        kft_queries = [
            "What is the function of serum urea?",
            "Which parameters require attention?",
            "What does serum creatinine indicate?",
            "Is my serum sodium normal?",
        ]
        for query in kft_queries:
            results = search_documents(query, top_k=3)
            assert results, f"Expected results for '{query}' across all reports"
            assert any(
                r["metadata"].get("document_name") == "Blood_report_2.pdf"
                for r in results
            ), f"Expected Blood_report_2.pdf for '{query}', got {results}"

        try:
            select_document("Blood_report_2.pdf")
            for query in kft_queries:
                results = search_documents(query, top_k=3)
                assert results, f"Expected results for active-doc query '{query}'"
                assert all(
                    r["metadata"].get("document_name") == "Blood_report_2.pdf"
                    for r in results
                ), f"Unexpected document for active-doc query '{query}': {results}"
        finally:
            clear_document_selection()

    print("PASS: Laboratory and uploaded-document queries retrieve expected chunks")


def run_all_tests():
    print("=" * 70)
    print("RETRIEVAL REGRESSION SUITE")
    print("=" * 70)

    test_explicit_document_type_targeting()
    test_missing_information_queries()
    test_typo_tolerant_queries()
    test_laboratory_and_uploaded_document_queries()

    print("\nAll retrieval regression tests passed!")


if __name__ == "__main__":
    run_all_tests()
