import io
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient

import src.generation.rag_pipeline as rag_pipeline
import src.retrieval.search as search_module
from src.ingestion.document_manager import (
    delete_document,
    validate_existing_pdf_filename,
)
from src.retrieval.document_context import clear_document_selection
from src.web.server import app


def _create_pdf_bytes(lines):
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line)
        y += 18
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _create_blank_pdf_bytes():
    doc = pymupdf.open()
    doc.new_page()
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _mock_web_llm(prompt):
    if "AVAILABLE SOURCES:" in prompt:
        return '{"grounded": true, "unsupported_claims": []}'
    return "Based on your uploaded report, the findings are noted in [Source 1]."


def test_end_to_end_web_workflow():
    clear_document_selection()
    uploaded_name = "e2e_synthetic_ecg.pdf"
    blank_name = "e2e_blank_scanned.pdf"

    try:
        with TestClient(app) as client:
            # 1. UI HTML, OpenAPI docs, and health endpoint
            home = client.get("/")
            assert home.status_code == 200
            assert "Medical Report Assistant" in home.text
            assert "Medical Safety Notice" in home.text
            assert home.headers.get("X-Content-Type-Options") == "nosniff"

            openapi = client.get("/openapi.json")
            assert openapi.status_code == 200
            assert openapi.json()["info"]["title"] == "Medical Report Assistant"

            health = client.get("/health")
            assert health.status_code == 200
            health_data = health.json()
            assert health_data["status"] == "ok"
            assert health_data["documents_count"] >= 1
            assert health.headers.get("Cache-Control") == "no-store"

            # 2. List documents
            docs_res = client.get("/api/documents")
            assert docs_res.status_code == 200
            assert len(docs_res.json()["documents"]) >= 1

            # 3. Invalid extension & corrupt upload errors
            bad_ext = client.post(
                "/api/documents/upload?filename=not_supported.exe",
                content=b"MZ binary payload",
            )
            assert bad_ext.status_code == 400
            assert bad_ext.json()["status"] == "invalid_file"

            bad_sig = client.post(
                "/api/documents/upload?filename=fake.pdf",
                content=b"not actually pdf bytes",
            )
            assert bad_sig.status_code == 400
            assert bad_sig.json()["status"] == "invalid_file"

            # 4. Scanned/blank PDF where Gemini Vision is offline and OCR returns empty text -> clear failure
            with (
                patch(
                    "src.document_processing.pdf_extractor.extract_text_from_image_bytes",
                    return_value=None,
                ),
                patch(
                    "src.document_processing.pdf_extractor.pytesseract.image_to_string",
                    return_value="",
                ),
            ):
                blank_res = client.post(
                    f"/api/documents/upload?filename={blank_name}",
                    content=_create_blank_pdf_bytes(),
                )
            assert blank_res.status_code == 422
            assert blank_res.json()["status"] == "failed"
            assert "OCR" in blank_res.json()["message"]

            # 5. Valid multipart/form-data PDF upload -> extraction -> chunking -> indexing
            ecg_bytes = _create_pdf_bytes([
                "SAMPLE MEDICAL REPORT",
                "Document Type: ECG Report",
                "Clinical Information: Evaluation of palpitations.",
                "Findings: Normal sinus rhythm at 74 beats per minute. No ST elevation.",
                "Impression: Normal electrocardiogram tracing.",
            ])
            up_res = client.post(
                "/api/documents/upload",
                files={"file": (uploaded_name, ecg_bytes, "application/pdf")},
                data={"replace": "false"},
            )
            assert up_res.status_code == 200, up_res.text
            up_json = up_res.json()
            assert up_json["status"] == "success"
            assert up_json["record"]["document_type"] == "ECG Report"
            assert up_json["record"]["chunk_count"] > 0

            # 6. Duplicate detection returns 409
            dup_res = client.post(
                f"/api/documents/upload?filename={uploaded_name}",
                content=ecg_bytes,
            )
            assert dup_res.status_code == 409
            assert dup_res.json()["status"] == "duplicate"

            # 7. PDF serving & path traversal protection
            pdf_res = client.get(f"/api/documents/{uploaded_name}/pdf")
            assert pdf_res.status_code == 200
            assert pdf_res.headers.get("Content-Type") == "application/pdf"
            assert pdf_res.content.startswith(b"%PDF-")

            trav_res = client.get("/api/documents/..%2F..%2F.env/pdf")
            assert trav_res.status_code == 400

            # 7b. Filename lookup validation preserves spaces while blocking traversal
            assert validate_existing_pdf_filename("my report 1.pdf") == "my report 1.pdf"

            # 7c. Malformed JSON field types return 400 via FastAPI validation handler
            bad_chat = client.post("/api/chat", json={"question": 123})
            assert bad_chat.status_code == 400
            bad_sel = client.post(
                "/api/documents/select",
                json={"document_name": 123},
            )
            assert bad_sel.status_code == 400

            # 7d. Empty Qdrant collection safety
            with patch.object(search_module, "count_chunks", return_value=0):
                assert search_module.search_documents("What are the MRI findings?") == []

            # 8. Focus document + Chat Q&A with citation & source card verification
            sel_res = client.post(
                "/api/documents/select",
                json={"document_name": uploaded_name},
            )
            assert sel_res.status_code == 200
            assert sel_res.json()["active_document"] == uploaded_name

            with patch.object(rag_pipeline, "generate_response", side_effect=_mock_web_llm):
                chat_res = client.post(
                    "/api/chat",
                    json={
                        "question": "What are the findings in my ECG report?",
                        "conversation_history": [],
                        "active_document": uploaded_name,
                    },
                )
                assert chat_res.status_code == 200
                chat_json = chat_res.json()
                assert chat_json["status"] == "success"
                assert chat_json["sources"]
                assert all(
                    s["document_name"] == uploaded_name
                    for s in chat_json["sources"]
                )

                client.post("/api/documents/select", json={"document_name": None})

            # 9. Re-ingest & delete uploaded document
            reingest_res = client.post(f"/api/documents/{uploaded_name}/reingest")
            assert reingest_res.status_code == 200
            assert reingest_res.json()["status"] == "success"

            del_res = client.delete(f"/api/documents/{uploaded_name}")
            assert del_res.status_code == 200
            assert del_res.json()["status"] == "deleted"

            # Clean up failed blank test entry
            client.delete(f"/api/documents/{blank_name}")

        print("PASS: Complete FastAPI end-to-end upload -> extraction -> retrieval -> answer -> citation -> delete flow passed!")
    finally:
        for name in (uploaded_name, blank_name):
            try:
                delete_document(name, delete_raw_file=True)
            except Exception:
                pass
        clear_document_selection()


if __name__ == "__main__":
    test_end_to_end_web_workflow()
