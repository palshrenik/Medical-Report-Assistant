from src.retrieval.search import search_documents


TEST_CASES = [
    # MRI Findings variations
    {
        "query": "What are the MRI findings?",
        "document_name": "sample_mri_report.pdf",
        "document_type": "MRI Report",
        "expected_section": "Findings",
    },
    {
        "query": "What did the radiologist observe in the MRI?",
        "document_name": "sample_mri_report.pdf",
        "document_type": "MRI Report",
        "expected_section": "Findings",
    },
    {
        "query": "Tell me about the abnormalities seen in the MRI.",
        "document_name": "sample_mri_report.pdf",
        "document_type": "MRI Report",
        "expected_section": "Findings",
    },

    # MRI Impression variations
    {
        "query": "What is the conclusion of the MRI report?",
        "document_name": "sample_mri_report.pdf",
        "document_type": "MRI Report",
        "expected_section": "Impression",
    },
    {
        "query": "Summarize the MRI impression.",
        "document_name": "sample_mri_report.pdf",
        "document_type": "MRI Report",
        "expected_section": "Impression",
    },

    # MRI Recommendation variations
    {
        "query": "What follow-up is suggested in the MRI report?",
        "document_name": "sample_mri_report.pdf",
        "document_type": "MRI Report",
        "expected_section": "Recommendation",
    },
    {
        "query": "What did the report advise?",
        "document_name": "sample_mri_report.pdf",
        "document_type": "MRI Report",
        "expected_section": "Recommendation",
    },

    # Clinical Information variations
    {
        "query": "Why was the MRI performed?",
        "document_name": "sample_mri_report.pdf",
        "document_type": "MRI Report",
        "expected_section": "Clinical Information",
    },
    {
        "query": "What symptoms did the patient have?",
        "document_name": "sample_mri_report.pdf",
        "document_type": "MRI Report",
        "expected_section": "Clinical Information",
    },

    # CT Additional Findings variations
    {
        "query": "What are the additional findings in the CT report?",
        "document_name": "sample_multipage_report.pdf",
        "document_type": "CT Report",
        "expected_section": "Additional Findings",
    },
    {
        "query": "Were there any other findings in the CT scan?",
        "document_name": "sample_multipage_report.pdf",
        "document_type": "CT Report",
        "expected_section": "Additional Findings",
    },
]


def sections_match(expected, actual):
    if not expected or not actual:
        return False

    expected = expected.lower()
    actual = actual.lower()

    if expected == actual:
        return True

    if expected == "impression":
        return actual in ["impression", "conclusion"]

    if expected == "findings":
        return actual in ["findings", "additional findings"]

    return False


def run_tests():
    passed = 0
    failed = 0

    print("=" * 70)
    print("RETRIEVAL QUESTION VARIATION TEST")
    print("=" * 70)

    for index, test in enumerate(TEST_CASES, start=1):

        results = search_documents(
            query=test["query"],
            top_k=1,
            document_type=test["document_type"],
            document_name=test["document_name"],
        )

        print(f"\nTest {index}")
        print("-" * 70)
        print(f"Question: {test['query']}")
        print(f"Expected section: {test['expected_section']}")

        if not results:
            print("FAIL: No chunks retrieved")
            failed += 1
            continue

        result = results[0]

        actual_section = result.get("section")
        metadata = result.get("metadata", {})

        print(f"Retrieved section: {actual_section}")
        print(f"Document: {metadata.get('document_name')}")
        print(f"Distance: {result.get('distance', 0):.4f}")

        print("Retrieved text:")
        print(result["text"])

        if sections_match(
            test["expected_section"],
            actual_section
        ):
            print("PASS")
            passed += 1
        else:
            print("FAIL")
            failed += 1

    total = len(TEST_CASES)
    accuracy = (passed / total) * 100 if total else 0

    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Variation retrieval accuracy: {accuracy:.2f}%")

    if failed == 0:
        print("\nAll question variation tests passed!")

    else:
        print("\nSome question variations need improvement.")


if __name__ == "__main__":
    run_tests()