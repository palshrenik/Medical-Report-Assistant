
"""
Ground-truth dataset for Medical Report Assistant retrieval evaluation.

Each test case identifies the document and chunk IDs that are relevant
to the query. Chunk IDs are taken from the actual processed JSON files.
"""

EVALUATION_DATASET = [
    {
        "query": "What are the findings in my MRI report?",
        "document_name": "sample_mri_report.pdf",
        "expected_relevant_chunks": [2],
    },
    {
        "query": "What is the impression of my MRI report?",
        "document_name": "sample_mri_report.pdf",
        "expected_relevant_chunks": [3],
    },
    {
        "query": "Why was the MRI scan performed?",
        "document_name": "sample_mri_report.pdf",
        "expected_relevant_chunks": [1],
    },
    {
        "query": "What abnormalities were found in the scanned MRI?",
        "document_name": "sample_scanned_report.pdf",
        "expected_relevant_chunks": [2],
    },
    {
        "query": "What did the CT scan find in the abdominal organs?",
        "document_name": "sample_multipage_report.pdf",
        "expected_relevant_chunks": [2],
    },
    {
        "query": "Was there any free fluid in the abdominal cavity?",
        "document_name": "sample_multipage_report.pdf",
        "expected_relevant_chunks": [4],
    },
    {
        "query": "What is the impression of the CT scan?",
        "document_name": "sample_multipage_report.pdf",
        "expected_relevant_chunks": [5],
    },
    {
        "query": "Which medicines are listed in my prescription?",
        "document_name": "sample_prescription.pdf",
        "expected_relevant_chunks": [4],
    },
    {
        "query": "What advice is given in my prescription?",
        "document_name": "sample_prescription.pdf",
        "expected_relevant_chunks": [5],
    },
    {
        "query": "What symptoms are mentioned in the prescription?",
        "document_name": "sample_prescription.pdf",
        "expected_relevant_chunks": [3],
    },
]
