from src.retrieval.search import search_documents


TEST_CASES = [
    {
        "question": "What are the findings in the MRI report?",
        "expected_type": "MRI Report",
        "expected_keywords": ["degenerative", "lumbar"],
    },
    {
        "question": "What is the impression of the MRI report?",
        "expected_type": "MRI Report",
        "expected_keywords": ["impression", "degenerative"],
    },
    {
        "question": "What does the CT scan report say?",
        "expected_type": "CT Report",
        "expected_keywords": ["ct", "abdominal"],
    },
    {
        "question": "What medicines are mentioned in the prescription?",
        "expected_type": "Prescription",
        "expected_keywords": ["medicine"],
    },
    {
        "question": "What does the scanned MRI report say?",
        "expected_type": "MRI Report",
        "expected_keywords": ["mri", "lumbar"],
    },
]


def run_retrieval_quality_tests():

    print("=" * 60)
    print("RETRIEVAL QUALITY EVALUATION")
    print("=" * 60)

    passed = 0
    failed = 0

    for index, test_case in enumerate(TEST_CASES, start=1):

        question = test_case["question"]

        print(f"\nTest {index}")
        print("-" * 60)
        print(f"Question: {question}")

        results = search_documents(
            query=question,
            top_k=3
        )

        if not results:

            print("FAIL: No documents retrieved")
            failed += 1
            continue

        top_result = results[0]

        metadata = top_result["metadata"]
        retrieved_type = metadata["document_type"]
        retrieved_name = metadata["document_name"]
        retrieved_text = top_result["text"].lower()

        print(f"Top document: {retrieved_name}")
        print(f"Document type: {retrieved_type}")
        print(f"Distance: {top_result['distance']:.4f}")

        expected_type = test_case["expected_type"]

        type_correct = retrieved_type == expected_type

        keyword_matches = [
            keyword
            for keyword in test_case["expected_keywords"]
            if keyword.lower() in retrieved_text
        ]

        keywords_correct = len(keyword_matches) > 0

        if type_correct and keywords_correct:

            print("PASS: Relevant document retrieved")
            passed += 1

        else:

            print("FAIL: Retrieval relevance issue")

            if not type_correct:
                print(f"Expected type: {expected_type}")

            if not keywords_correct:
                print(
                    "Expected keywords:",
                    test_case["expected_keywords"]
                )

            failed += 1

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total tests: {len(TEST_CASES)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    accuracy = (passed / len(TEST_CASES)) * 100

    print(f"Retrieval accuracy: {accuracy:.2f}%")

    if failed == 0:
        print("\nAll retrieval quality tests passed!")

    else:
        print("\nSome retrieval quality tests need improvement.")


if __name__ == "__main__":
    run_retrieval_quality_tests()