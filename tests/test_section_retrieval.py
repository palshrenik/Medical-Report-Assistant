from src.retrieval.search import search_documents


TEST_CASES = [
    {
        "question": "What is the impression of the MRI report?",
        "expected_section": "Section: Impression",
        "expected_document": "sample_mri_report.pdf",
    },
    {
        "question": "What are the MRI findings?",
        "expected_section": "Section: Findings",
        "expected_document": "sample_mri_report.pdf",
    },
    {
        "question": "What recommendation is given in the MRI report?",
        "expected_section": "Section: Recommendation",
        "expected_document": "sample_mri_report.pdf",
    },
    {
        "question": "What is the impression of the CT scan?",
        "expected_section": "Section: Impression",
        "expected_document": "sample_multipage_report.pdf",
    },
    {
        "question": "What are the additional findings in the CT report?",
        "expected_section": "Section: Additional Findings",
        "expected_document": "sample_multipage_report.pdf",
    },
]


def run_tests():

    print("=" * 70)
    print("SECTION-AWARE RETRIEVAL TEST")
    print("=" * 70)

    passed = 0
    failed = 0

    for index, test_case in enumerate(TEST_CASES, start=1):

        print(f"\nTest {index}")
        print("-" * 70)

        question = test_case["question"]

        print(f"Question: {question}")

        results = search_documents(
            query=question,
            top_k=3
        )

        if not results:

            print("FAIL: No results returned")
            failed += 1
            continue

        top_result = results[0]

        metadata = top_result["metadata"]
        retrieved_text = top_result["text"]

        print(f"Document: {metadata['document_name']}")
        print(f"Distance: {top_result['distance']:.4f}")
        print(f"Retrieved chunk:\n{retrieved_text}")

        correct_document = (
            metadata["document_name"]
            == test_case["expected_document"]
        )

        correct_section = (
            test_case["expected_section"]
            in retrieved_text
        )

        if correct_document and correct_section:

            print("PASS: Correct document and section retrieved")
            passed += 1

        else:

            print("FAIL: Retrieval mismatch")

            if not correct_document:

                print(
                    "Expected document:",
                    test_case["expected_document"]
                )

            if not correct_section:

                print(
                    "Expected section:",
                    test_case["expected_section"]
                )

            failed += 1

    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    print(f"Total tests: {len(TEST_CASES)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    accuracy = (passed / len(TEST_CASES)) * 100

    print(f"Section retrieval accuracy: {accuracy:.2f}%")

    if failed == 0:

        print("\nAll section retrieval tests passed!")

    else:

        print("\nSome section retrieval tests failed.")


if __name__ == "__main__":
    run_tests()