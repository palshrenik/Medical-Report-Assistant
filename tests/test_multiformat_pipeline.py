import io
import json
import struct
import unittest
from pathlib import Path
from unittest.mock import patch

import docx
import numpy as np
import pydicom
import pymupdf
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

import src.generation.rag_pipeline as rag_pipeline
import src.ingestion.document_manager as document_manager
from src.retrieval.document_context import clear_document_selection
from src.web.server import app


def _make_pdf_bytes(lines):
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


def _make_encrypted_pdf_bytes():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Confidential medical report")
    buf = io.BytesIO()
    doc.save(
        buf,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()
    return buf.getvalue()


def _make_report_image_bytes(lines, img_format="PNG"):
    img = Image.new("RGB", (1100, 600), color="white")
    draw = ImageDraw.Draw(img)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill="black")
        y += 45
    buf = io.BytesIO()
    img.save(buf, format=img_format)
    return buf.getvalue()


def _make_multipage_tiff_bytes(pages_lines):
    images = []
    for lines in pages_lines:
        img = Image.new("RGB", (1100, 500), color="white")
        draw = ImageDraw.Draw(img)
        y = 40
        for line in lines:
            draw.text((40, y), line, fill="black")
            y += 45
        images.append(img)
    buf = io.BytesIO()
    images[0].save(
        buf,
        format="TIFF",
        save_all=True,
        append_images=images[1:],
    )
    return buf.getvalue()


def _make_docx_bytes(paragraphs, table_rows):
    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    if table_rows:
        table = d.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _build_minimal_ole2_cfb(streams):
    """
    Build a minimal valid OLE2 Compound File Binary (512-byte sectors) containing
    the given list of (name, data_bytes) streams in the root directory.
    """
    sector_size = 512
    data_sectors = []
    dir_entries = []

    # Root entry (index 0)
    root_entry = bytearray(128)
    root_name = "Root Entry".encode("utf-16le") + b"\x00\x00"
    root_entry[0 : len(root_name)] = root_name
    struct.pack_into("<H", root_entry, 64, len(root_name))
    root_entry[66] = 5  # STGTY_ROOT
    root_entry[67] = 1  # BLACK
    struct.pack_into("<III", root_entry, 68, 0xFFFFFFFF, 0xFFFFFFFF, 1 if streams else 0xFFFFFFFF)
    struct.pack_into("<II", root_entry, 116, 0xFFFFFFFE, 0)
    dir_entries.append(bytes(root_entry))

    next_sec = 2  # sector 0 = FAT, sector 1 = Directory
    fat_entries = [0xFFFFFFFD, 0xFFFFFFFE]  # sec 0 = FATSECT, sec 1 = ENDOFCHAIN (dir)

    for idx, (name, raw) in enumerate(streams, start=1):
        # Pad stream to at least 4096 bytes so it uses regular FAT sectors (not MiniFAT)
        padded_len = max(4096, ((len(raw) + sector_size - 1) // sector_size) * sector_size)
        padded = raw + b"\x00" * (padded_len - len(raw))
        n_secs = len(padded) // sector_size
        start_sec = next_sec
        for s in range(n_secs):
            data_sectors.append(padded[s * sector_size : (s + 1) * sector_size])
            fat_entries.append(next_sec + 1 if s < n_secs - 1 else 0xFFFFFFFE)
            next_sec += 1

        entry = bytearray(128)
        u16_name = name.encode("utf-16le") + b"\x00\x00"
        entry[0 : len(u16_name)] = u16_name
        struct.pack_into("<H", entry, 64, len(u16_name))
        entry[66] = 2  # STGTY_STREAM
        entry[67] = 1  # BLACK
        right_sib = idx + 1 if idx < len(streams) else 0xFFFFFFFF
        struct.pack_into("<III", entry, 68, 0xFFFFFFFF, right_sib, 0xFFFFFFFF)
        struct.pack_into("<II", entry, 116, start_sec, len(raw))
        dir_entries.append(bytes(entry))

    while len(dir_entries) < 4:
        dir_entries.append(b"\x00" * 128)
    dir_sector = b"".join(dir_entries[:4])

    fat_sector = bytearray(b"\xff" * sector_size)
    for idx, val in enumerate(fat_entries[:128]):
        struct.pack_into("<I", fat_sector, idx * 4, val)

    header = bytearray(512)
    header[0:8] = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    struct.pack_into("<HHHHHH", header, 24, 0x003E, 0x0003, 0xFFFE, 9, 6, 0)
    struct.pack_into("<IIIIII", header, 44, 1, 1, 0, 4096, 0xFFFFFFFE, 0)
    struct.pack_into("<II", header, 68, 0xFFFFFFFE, 0)
    struct.pack_into("<I", header, 76, 0)  # DIFAT[0] = sector 0 (FAT)
    for k in range(1, 109):
        struct.pack_into("<I", header, 76 + k * 4, 0xFFFFFFFF)

    return bytes(header) + bytes(fat_sector) + dir_sector + b"".join(data_sectors)


def _make_ole2_doc_bytes(text_str, encrypted=False):
    """Create a valid OLE2 .doc binary with FIB + 1Table Clx/PlcPcd piece table."""
    text_bytes = text_str.encode("cp1252")
    word_stream = bytearray(4096)
    struct.pack_into("<HH", word_stream, 0, 0xA5EC, 193)
    flags = 0x0200 | (0x0100 if encrypted else 0)  # fWhichTblStm=1Table
    struct.pack_into("<H", word_stream, 10, flags)

    # FIB dynamic lengths: csw=14, cslw=22, cbRgFcLcb=93
    struct.pack_into("<H", word_stream, 32, 14)
    struct.pack_into("<H", word_stream, 62, 22)
    struct.pack_into("<I", word_stream, 64 + 12, len(text_str))  # ccpText
    struct.pack_into("<H", word_stream, 152, 93)

    text_offset = 1024
    word_stream[text_offset : text_offset + len(text_bytes)] = text_bytes

    # Build Clx -> Pcdt (0x02) -> PlcPcd for 1 compressed piece
    pcd = bytearray(8)
    fc_val = 0x40000000 | (text_offset * 2)
    struct.pack_into("<I", pcd, 2, fc_val)
    plcpcd = struct.pack("<II", 0, len(text_str)) + bytes(pcd)
    clx = b"\x02" + struct.pack("<I", len(plcpcd)) + plcpcd
    table_stream = clx + b"\x00" * max(0, 4096 - len(clx))

    struct.pack_into("<II", word_stream, 154 + 33 * 8, 0, len(clx))  # fcClx, lcbClx

    return _build_minimal_ole2_cfb([("WordDocument", bytes(word_stream)), ("1Table", table_stream)])


def _make_dicom_bytes():
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset("synthetic_mri.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.PatientName = "Test^Patient"
    ds.PatientID = "PAT-9001"
    ds.Modality = "MR"
    ds.StudyDescription = "MRI Brain Without Contrast"
    ds.SeriesDescription = "Axial T2 FLAIR"
    ds.BodyPartExamined = "BRAIN"
    ds.StudyDate = "20261115"
    ds.InstitutionName = "Central Imaging Center"
    ds.StudyComments = "Clinical evaluation of persistent headaches. No acute intracranial hemorrhage noted in study comments."

    arr = np.linspace(0, 255, 64 * 64, dtype=np.uint16).reshape((64, 64))
    ds.Rows, ds.Columns = 64, 64
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


def _mock_rag_llm(prompt):
    if "AVAILABLE SOURCES:" in prompt:
        return '{"grounded": true, "unsupported_claims": []}'
    return "Based on the uploaded document, the findings are documented in [Source 1]."


class TestMultiFormatPipeline(unittest.TestCase):
    def setUp(self):
        clear_document_selection()
        self.created_docs = []

    def tearDown(self):
        for doc_name in self.created_docs:
            try:
                document_manager.delete_document(doc_name, delete_raw_file=True)
            except Exception:
                pass
        clear_document_selection()

    def _upload_and_verify_qa(self, client, filename, content_bytes, query, expected_substring, mime="application/octet-stream"):
        self.created_docs.append(filename)
        res = client.post(
            "/api/documents/upload",
            files={"file": (filename, content_bytes, mime)},
            data={"replace": "true"},
        )
        self.assertEqual(res.status_code, 200, f"Upload failed for {filename}: {res.text}")
        data = res.json()
        self.assertEqual(data["status"], "success", data)
        rec = data["record"]
        self.assertGreater(rec["chunk_count"], 0)
        self.assertTrue(rec.get("document_id"))
        self.assertTrue(rec.get("file_type"))

        details = client.get(f"/api/documents/{filename}/details")
        self.assertEqual(details.status_code, 200)
        extracted_text = details.json()["extracted_text"]
        self.assertIn(expected_substring.lower(), extracted_text.lower())

        with patch.object(rag_pipeline, "generate_response", side_effect=_mock_rag_llm):
            chat = client.post(
                "/api/chat",
                json={
                    "question": query,
                    "active_document": filename,
                    "top_k": 4,
                },
            )
            self.assertEqual(chat.status_code, 200)
            chat_json = chat.json()
            self.assertEqual(chat_json["status"], "success", chat_json)
            self.assertTrue(chat_json["sources"])
            self.assertTrue(all(s["document_name"] == filename for s in chat_json["sources"]))
            self.assertTrue(any(expected_substring.lower() in s["text"].lower() for s in chat_json["sources"]))
        return rec

    def test_all_supported_formats_end_to_end(self):
        with TestClient(app) as client:
            # 1. PDF
            pdf_bytes = _make_pdf_bytes([
                "Document Type: Laboratory Report",
                "Findings: Serum Potassium is 4.2 mmol/L (Reference: 3.5-5.0).",
                "Impression: Normal electrolyte panel.",
            ])
            self._upload_and_verify_qa(
                client, "test_mf_lab.pdf", pdf_bytes,
                "What is the serum potassium level?", "4.2",
            )

            # 2. JPG & PNG via real local Tesseract OCR (Gemini OCR mocked offline)
            with patch("src.document_processing.pdf_extractor.extract_text_from_image_bytes", return_value=None):
                jpg_bytes = _make_report_image_bytes([
                    "LABORATORY REPORT",
                    "Findings: Hemoglobin is 14.1 g/dL.",
                    "Impression: Normal hemoglobin value.",
                ], img_format="JPEG")
                self._upload_and_verify_qa(
                    client, "test_mf_scan.jpg", jpg_bytes,
                    "What is the hemoglobin value?", "hemoglobin",
                )

                png_bytes = _make_report_image_bytes([
                    "ECHOCARDIOGRAPHY REPORT",
                    "Findings: Left ventricular ejection fraction is 62 percent.",
                    "Impression: Normal systolic function.",
                ], img_format="PNG")
                self._upload_and_verify_qa(
                    client, "test_mf_echo.png", png_bytes,
                    "What is the ejection fraction?", "62",
                )

                # 3. Multi-page TIFF
                tiff_bytes = _make_multipage_tiff_bytes([
                    ["CT REPORT", "Clinical Information: Abdominal pain evaluation."],
                    ["Findings: Liver and spleen appear unremarkable.", "Impression: Normal CT abdomen."],
                ])
                tiff_rec = self._upload_and_verify_qa(
                    client, "test_mf_ct.tiff", tiff_bytes,
                    "What are the CT findings?", "unremarkable",
                )
                self.assertEqual(tiff_rec["total_pages"], 2)

            # Preview endpoint works for TIFF
            prev_tiff = client.get("/api/documents/test_mf_ct.tiff/preview?page=2")
            self.assertEqual(prev_tiff.status_code, 200)
            self.assertEqual(prev_tiff.headers.get("Content-Type"), "image/png")

            # 4. Word DOCX with text and table
            docx_bytes = _make_docx_bytes(
                ["Laboratory Report", "Clinical Information: Routine metabolic panel."],
                [["Test", "Result", "Reference"], ["Creatinine", "0.9 mg/dL", "0.6-1.2 mg/dL"]],
            )
            self._upload_and_verify_qa(
                client, "test_mf_metabolic.docx", docx_bytes,
                "What is the creatinine result?", "0.9 mg/dL",
            )

            # 5. Word DOC (genuine OLE2 binary with table delimiters + RTF variant)
            ole_doc_bytes = _make_ole2_doc_bytes(
                "Discharge Summary\rClinical Information: Admitted for chest discomfort.\r"
                "Findings:\rTroponin\x070.01 ng/mL\x07Normal\x07\x07"
                "Impression: Acute coronary syndrome ruled out.\r"
            )
            self._upload_and_verify_qa(
                client, "test_mf_discharge.doc", ole_doc_bytes,
                "What was the troponin result?", "0.01 ng/mL",
            )

            rtf_doc_bytes = br"{\rtf1\ansi\deff0 {\fonttbl{\f0 Arial;}} Ultrasound Report\par Findings: Gallbladder is normal without stones.\par Impression: Unremarkable ultrasound.\par}"
            self._upload_and_verify_qa(
                client, "test_mf_us.doc", rtf_doc_bytes,
                "What does the ultrasound show about the gallbladder?", "gallbladder",
            )

            # 6. HTML (with script stripped & safe download header)
            html_bytes = (
                b"<html><head><title>Lab Report</title><script>alert(1)</script></head>"
                b"<body><h1>Laboratory Report</h1><p>Findings: Glucose fasting test results.</p>"
                b"<table><tr><th>Analyte</th><th>Value</th></tr><tr><td>Fasting Glucose</td><td>92 mg/dL</td></tr></table>"
                b"</body></html>"
            )
            self._upload_and_verify_qa(
                client, "test_mf_glucose.html", html_bytes,
                "What is the fasting glucose value?", "92 mg/dL",
            )
            html_dl = client.get("/api/documents/test_mf_glucose.html/file")
            self.assertEqual(html_dl.status_code, 200)
            self.assertNotIn("text/html", html_dl.headers.get("Content-Type", ""))

            # 7. TXT
            txt_bytes = b"Prescription\nMedications: Atorvastatin 20 mg once daily at bedtime.\nAdvice: Follow-up lipid panel in 3 months."
            self._upload_and_verify_qa(
                client, "test_mf_rx.txt", txt_bytes,
                "What medication is prescribed?", "Atorvastatin",
            )

            # 8. DICOM (.dcm)
            dcm_bytes = _make_dicom_bytes()
            dcm_rec = self._upload_and_verify_qa(
                client, "test_mf_brain.dcm", dcm_bytes,
                "What modality and body part are in the DICOM study?", "Axial T2 FLAIR",
            )
            self.assertTrue(dcm_rec["has_pixel_data"])
            dcm_details = client.get("/api/documents/test_mf_brain.dcm/details").json()["extracted_text"]
            self.assertIn("not performed", dcm_details.lower())
            dcm_prev = client.get("/api/documents/test_mf_brain.dcm/preview")
            self.assertEqual(dcm_prev.status_code, 200)
            self.assertEqual(dcm_prev.headers.get("Content-Type"), "image/png")

            # 9. HL7 (.hl7)
            hl7_bytes = (
                b"MSH|^~\\&|LAB|HOSP|EHR|CLINIC|202611151030||ORU^R01|MSG001|P|2.5\r"
                b"PID|1||PAT42||Doe^Jane||19900510|F\r"
                b"OBR|1||ORD100|CBC^Complete Blood Count^LN|||202611151000\r"
                b"OBX|1|NM|718-7^Hemoglobin^LN||11.4|g/dL|12.0-15.5|L|||F\r"
                b"NTE|1||Mildly below reference interval.\r"
            )
            self._upload_and_verify_qa(
                client, "test_mf_cbc.hl7", hl7_bytes,
                "What is the hemoglobin value in the HL7 report?", "11.4",
            )

            # 10. XML (Generic XML, CDA XML, FHIR XML)
            generic_xml = b"<MedicalReport><Type>X-Ray Report</Type><Findings>Clear lung fields bilaterally. No pneumothorax.</Findings><Impression>Normal chest radiograph.</Impression></MedicalReport>"
            self._upload_and_verify_qa(
                client, "test_mf_xray.xml", generic_xml,
                "What are the chest X-ray findings?", "pneumothorax",
            )

            fhir_xml = (
                b'<Observation xmlns="http://hl7.org/fhir">'
                b'<id value="obs-1"/>'
                b'<status value="final"/>'
                b'<code><coding><display value="Thyroid Stimulating Hormone"/></coding></code>'
                b'<valueQuantity><value value="2.1"/><unit value="mIU/L"/></valueQuantity>'
                b'</Observation>'
            )
            fhir_xml_rec = self._upload_and_verify_qa(
                client, "test_mf_tsh_fhir.xml", fhir_xml,
                "What is the TSH value?", "2.1",
            )
            self.assertEqual(fhir_xml_rec["file_type"], "fhir_xml")

            cda_xml = (
                b'<ClinicalDocument xmlns="urn:hl7-org:v3">'
                b'<title>Outpatient Consultation Note</title>'
                b'<component><structuredBody><component><section>'
                b'<title>Assessment</title>'
                b'<text><paragraph>Vitamin D deficiency noted at 18 ng/mL.</paragraph></text>'
                b'</section></component></structuredBody></component>'
                b'</ClinicalDocument>'
            )
            cda_rec = self._upload_and_verify_qa(
                client, "test_mf_cda.xml", cda_xml,
                "What is the Vitamin D assessment?", "18 ng/mL",
            )
            self.assertEqual(cda_rec["file_type"], "cda_xml")

            # 11. FHIR JSON (.json)
            fhir_json = json.dumps({
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "DiagnosticReport",
                            "id": "dr-1",
                            "status": "final",
                            "code": {"text": "Lipid Panel"},
                            "conclusion": "Total cholesterol is within desirable range.",
                        }
                    },
                    {
                        "resource": {
                            "resourceType": "Observation",
                            "id": "obs-chol",
                            "status": "final",
                            "code": {"coding": [{"display": "Total Cholesterol"}]},
                            "valueQuantity": {"value": 178, "unit": "mg/dL"},
                            "referenceRange": [{"text": "< 200 mg/dL"}],
                        }
                    },
                ],
            }).encode("utf-8")
            fhir_json_rec = self._upload_and_verify_qa(
                client, "test_mf_lipid.json", fhir_json,
                "What is the total cholesterol in the FHIR report?", "178 mg/dL",
            )
            self.assertEqual(fhir_json_rec["file_type"], "fhir_json")

            # 12. Same-stem multi-format isolation (report_same.pdf vs report_same.docx)
            pdf_same = _make_pdf_bytes([
                "MRI Report",
                "Findings: Lumbar spine shows mild disc bulge at L4-L5.",
            ])
            docx_same = _make_docx_bytes(
                ["Laboratory Report", "Findings: Serum ferritin is 85 ng/mL."],
                [],
            )
            self.created_docs.extend(["test_mf_same.pdf", "test_mf_same.docx"])
            r_pdf = client.post(
                "/api/documents/upload",
                files={"file": ("test_mf_same.pdf", pdf_same, "application/pdf")},
                data={"replace": "true"},
            )
            r_docx = client.post(
                "/api/documents/upload",
                files={"file": ("test_mf_same.docx", docx_same, "application/octet-stream")},
                data={"replace": "true"},
            )
            self.assertEqual(r_pdf.status_code, 200)
            self.assertEqual(r_docx.status_code, 200)

            with patch.object(rag_pipeline, "generate_response", side_effect=_mock_rag_llm):
                q_docx = client.post(
                    "/api/chat",
                    json={"question": "What is my ferritin level?", "active_document": "test_mf_same.docx"},
                )
                self.assertEqual(q_docx.status_code, 200)
                self.assertTrue(all(s["document_name"] == "test_mf_same.docx" for s in q_docx.json()["sources"]))

                q_pdf = client.post(
                    "/api/chat",
                    json={"question": "What does the lumbar spine show?", "active_document": "test_mf_same.pdf"},
                )
                self.assertEqual(q_pdf.status_code, 200)
                self.assertTrue(all(s["document_name"] == "test_mf_same.pdf" for s in q_pdf.json()["sources"]))

            # 13. Missing information handling
            with patch.object(rag_pipeline, "generate_response", side_effect=_mock_rag_llm):
                missing_chat = client.post(
                    "/api/chat",
                    json={
                        "question": "What is my blood group in this FHIR lipid report?",
                        "active_document": "test_mf_lipid.json",
                    },
                )
                self.assertEqual(missing_chat.status_code, 200)
                self.assertEqual(missing_chat.json()["status"], "no_information")

    def test_error_handling_and_validation(self):
        with TestClient(app) as client:
            # Unsupported extension
            r1 = client.post("/api/documents/upload?filename=bad.xyz", content=b"hello")
            self.assertEqual(r1.status_code, 400)
            self.assertEqual(r1.json()["status"], "invalid_file")

            # Empty file
            r2 = client.post("/api/documents/upload?filename=empty.txt", content=b"")
            self.assertEqual(r2.status_code, 400)
            self.assertEqual(r2.json()["status"], "invalid_file")

            # Password-protected PDF
            enc_pdf = _make_encrypted_pdf_bytes()
            self.created_docs.append("test_mf_locked.pdf")
            r3 = client.post("/api/documents/upload?filename=test_mf_locked.pdf", content=enc_pdf)
            self.assertEqual(r3.status_code, 422)
            self.assertIn("password-protected", r3.json()["message"].lower())

            # Encrypted OLE2 .doc
            enc_doc = _make_ole2_doc_bytes("secret", encrypted=True)
            r4 = client.post("/api/documents/upload?filename=locked.doc", content=enc_doc)
            self.assertEqual(r4.status_code, 400)
            self.assertIn("password-protected", r4.json()["message"].lower())

            # Corrupted PNG
            r5 = client.post("/api/documents/upload?filename=bad.png", content=b"\x89PNG\r\n\x1a\ncorrupt")
            self.assertEqual(r5.status_code, 400)

            # Corrupted DICOM
            r6 = client.post("/api/documents/upload?filename=bad.dcm", content=b"NOT_A_DICOM_FILE")
            self.assertEqual(r6.status_code, 400)

            # Malformed XML
            r7 = client.post("/api/documents/upload?filename=bad.xml", content=b"<broken><tag></broken>")
            self.assertEqual(r7.status_code, 400)

            # Non-FHIR JSON
            r8 = client.post("/api/documents/upload?filename=not_fhir.json", content=b'{"hello": "world"}')
            self.assertEqual(r8.status_code, 400)
            self.assertIn("resourcetype", r8.json()["message"].lower())

            # Invalid HL7
            r9 = client.post("/api/documents/upload?filename=bad.hl7", content=b"OBX|1|NM|ABC||10")
            self.assertEqual(r9.status_code, 400)

            # Oversized upload (>25 MB)
            oversized = b"A" * (document_manager.MAX_UPLOAD_BYTES + 1)
            r10 = client.post("/api/documents/upload?filename=huge.txt", content=oversized)
            self.assertEqual(r10.status_code, 413)


if __name__ == "__main__":
    unittest.main(verbosity=2)
