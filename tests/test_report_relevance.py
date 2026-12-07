
from src.retrieval.search import is_report_related_query

test_cases = [
    ("What does my MRI report say?", True),
    ("Explain the findings in my report", True),
    ("What does my CT scan show?", True),
    ("What is mentioned in the impression section?", True),
    ("What medicines are listed in my prescription?", True),
    ("What does my diagnosis mean?", True),
    ("Summarize my medical report", True),
    ("Is my haemoglobin level normal?", True),
    ("Why is my haemoglobin level below the normal range?", True),
    ("Is my RBC count normal?", True),
    ("What is my platelet count?", True),
    ("What is the function of serum urea?", True),
    ("Which parameters require attention?", True),
    ("What does serum creatinine indicate?", True),

    ("What is artificial intelligence?", False),
    ("How does machine learning help detect diseases?", False),
    ("Explain Python programming", False),
    ("What is the capital of France?", False),
    ("How do I cook pasta?", False),
]

passed = 0

for query, expected in test_cases:
    result = is_report_related_query(query)

    if result == expected:
        print(f"PASS: {query}")
        passed += 1
    else:
        print(
            f"FAIL: {query} | "
            f"Expected: {expected}, Got: {result}"
        )

print(f"\nResults: {passed}/{len(test_cases)} passed")
