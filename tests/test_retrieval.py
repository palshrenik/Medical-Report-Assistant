from src.retrieval.search import search_documents, detect_document_type
from src.vector_store.qdrant_store import get_all_metadatas


TEST_CASES = [
    {
        "question": "What abnormalities were found in my MRI report?",
        "expected_type": "MRI Report",
        "expected_document": "sample_mri_report.pdf"
    },
    {
        "question": "What medicines were prescribed?",
        "expected_type": "Prescription",
        "expected_document": "sample_prescription.pdf"
    },
    {
        "question": "What does my CT scan report say?",
        "expected_type": "CT Report",
        "expected_document": "sample_multipage_report.pdf"
    },
    {
        "question": "Explain my blood test results",
        "expected_type": "Laboratory Report",
        "expected_document": None
    },
]


def run_retrieval_tests():

    total_tests = len(TEST_CASES)
    passed_tests = 0

    print("=" * 60)
    print("RETRIEVAL EVALUATION")
    print("=" * 60)

    for index, test_case in enumerate(TEST_CASES, start=1):

        question = test_case["question"]
        expected_type = test_case["expected_type"]
        expected_document = test_case["expected_document"]

        print(f"\nTest {index}: {question}")

        detected_type = detect_document_type(question)

        results = search_documents(
            query=question,
            top_k=3
        )

        retrieved_types = {
            result["metadata"]["document_type"]
            for result in results
        }

        retrieved_documents = {
            result["metadata"]["document_name"]
            for result in results
        }

        type_correct = detected_type == expected_type

        if expected_document is None:
            has_lab_report = any(
                (meta or {}).get("document_type") == expected_type
                for meta in get_all_metadatas()
            )
            if has_lab_report:
                document_correct = (
                    len(results) > 0 and expected_type in retrieved_types
                )
            else:
                document_correct = len(results) == 0
        else:
            document_correct = expected_document in retrieved_documents

        if type_correct and document_correct:
            print("Status: PASS")
            passed_tests += 1
        else:
            print("Status: FAIL")

        print(f"Expected type: {expected_type}")
        print(f"Detected type: {detected_type}")
        print(f"Retrieved types: {retrieved_types}")
        print(f"Retrieved documents: {retrieved_documents}")

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")

    accuracy = (passed_tests / total_tests) * 100

    print(f"Retrieval test accuracy: {accuracy:.2f}%")

    if passed_tests == total_tests:
        print("\nAll retrieval tests passed!")
    else:
        print("\nSome retrieval tests failed.")
        raise AssertionError(
            f"Retrieval tests failed: {passed_tests}/{total_tests} passed"
        )


if __name__ == "__main__":
    run_retrieval_tests()