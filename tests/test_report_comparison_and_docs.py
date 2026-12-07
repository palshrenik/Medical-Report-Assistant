import io
from pathlib import Path

import pymupdf

import src.ingestion.document_manager as document_manager
from src.retrieval.document_context import (
    clear_document_selection,
    get_active_document,
    select_document,
)


def _create_synthetic_pdf_bytes(text_lines):
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in text_lines:
        page.insert_text((72, y), line)
        y += 18
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def test_document_lifecycle_and_error_handling():
    clear_document_selection()

    # 1. Existing sample documents should be listed as ready
    docs = document_manager.list_managed_documents()
    doc_names = {d["document_name"] for d in docs}
    assert "sample_mri_report.pdf" in doc_names
    assert "sample_multipage_report.pdf" in doc_names

    # 2. Reject invalid extension, path traversal, and corrupt PDF bytes
    bad_ext = document_manager.upload_and_ingest_pdf("notes.txt", b"hello")
    assert bad_ext["status"] == "invalid_file"

    bad_pdf = document_manager.upload_and_ingest_pdf("../../evil.pdf", b"not a pdf")
    assert bad_pdf["status"] == "invalid_file"

    # 3. Upload valid synthetic PDF, detect duplicates, re-ingest, and delete
    temp_name = "test_temp_synthetic_ecg.pdf"
    pdf_bytes = _create_synthetic_pdf_bytes([
        "SAMPLE MEDICAL REPORT",
        "Document Type: ECG Report",
        "Clinical Information: Routine cardiac checkup.",
        "Findings: Normal sinus rhythm at 72 bpm.",
        "Impression: Normal ECG tracing.",
    ])

    try:
        upload_res = document_manager.upload_and_ingest_pdf(temp_name, pdf_bytes)
        assert upload_res["status"] == "success", upload_res
        assert upload_res["record"]["document_type"] == "ECG Report"
        assert upload_res["record"]["chunk_count"] > 0

        # Duplicate filename rejected
        dup_name = document_manager.upload_and_ingest_pdf(temp_name, pdf_bytes)
        assert dup_name["status"] == "duplicate"

        # Duplicate content under another name rejected
        dup_content = document_manager.upload_and_ingest_pdf("other_name_copy.pdf", pdf_bytes)
        assert dup_content["status"] == "duplicate"

        # Re-ingest succeeds
        reingest_res = document_manager.reingest_document(temp_name)
        assert reingest_res["status"] == "success", reingest_res

        # Active selection clears when deleted
        select_document(temp_name)
        assert get_active_document() == temp_name

        del_res = document_manager.delete_document(temp_name, delete_raw_file=True)
        assert del_res["status"] == "deleted"
        assert get_active_document() is None
        assert not (Path("data/raw/reports") / temp_name).exists()
    finally:
        # Ensure clean state even if an assertion failed
        try:
            document_manager.delete_document(temp_name, delete_raw_file=True)
        except Exception:
            pass
        clear_document_selection()

    print("PASS: Document upload, duplicate detection, re-ingest, and delete work cleanly")


def run_all_tests():
    print("=" * 70)
    print("DOCUMENT MANAGEMENT TESTS")
    print("=" * 70)
    test_document_lifecycle_and_error_handling()
    print("\nAll document management tests passed!")


if __name__ == "__main__":
    run_all_tests()
