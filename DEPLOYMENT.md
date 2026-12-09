# Deployment & Operations Guide — Medical Report Assistant

## Important Medical Safety Disclaimer
Medical Report Assistant is an educational and report-understanding application, **not** a clinical or diagnostic tool. It must not be used to diagnose conditions, prescribe medications, or replace qualified healthcare professionals.

---

## 1. Local Setup (Windows PowerShell)

1. **Create and activate the virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install pinned dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Configure environment variables**:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and set `GEMINI_API_KEY` (primary) and `GROQ_API_KEY` (fallback). Never commit `.env` to git.
4. **Install Tesseract OCR** *(optional, for offline OCR)*:
   Install Tesseract OCR on Windows and ensure `tesseract.exe` is in `PATH` for offline OCR fallback on scanned PDFs and image reports (`.jpg`, `.jpeg`, `.png`, `.tiff`, `.tif`).
5. **Ingest sample or custom reports** (optional if using the UI upload):
   Place any supported medical documents (`.pdf`, `.jpg`, `.jpeg`, `.png`, `.tiff`, `.tif`, `.docx`, `.doc`, `.html`, `.txt`, `.dcm`, `.xml`, `.hl7`, FHIR `.json`) into `data/raw/reports/` and run:
   ```powershell
   python -m src.ingestion.ingest_documents
   ```
6. **Start the FastAPI + Uvicorn Web UI & API server**:
   ```powershell
   python -m src.web.server
   ```
   (Or run `uvicorn src.web.server:app --host 127.0.0.1 --port 8000`.)
   Open `http://127.0.0.1:8000` in your browser (interactive API docs are available at `http://127.0.0.1:8000/docs`).
7. **Health check**:
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/health
   ```

---

## 2. Security, Privacy & Backup Controls

- **Secrets management**: `.env` is excluded via `.gitignore`. Only `.env.example` belongs in source control.
- **Private document isolation**: `data/raw/`, `data/processed/`, and `vector_store/` are gitignored and never checked into source control.
- **Upload & file-serving safeguards**: Uploads sanitize filenames against path traversal, enforce supported extensions and file-signature/content validation, reject encrypted or corrupted files, limit upload size to 25 MB, and detect duplicate filenames or SHA-256 content hashes. User-uploaded `.html` and `.xml` files are served as `application/octet-stream` attachments on `/api/documents/{name}/file` to avoid XSS on the app origin.
- **HTTP security headers**: API responses include `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, and `Referrer-Policy: no-referrer`.
- **Logging hygiene**: Web server logs record HTTP method, route path, and status code without logging raw medical report text, query strings, or API keys.
- **Backup & recovery**: Regularly back up `./data` and `./vector_store`. If `vector_store/qdrant_db` is lost while `data/raw/reports/` is preserved, rebuild the index by running `python -m src.ingestion.ingest_documents` (or `python -m src.vector_store.qdrant_store` from saved embeddings).

---

## 3. Automated Verification Suite

Stop any running web server instance first (so local Qdrant storage is unlocked), then run:
```powershell
python -m tests.run_all_tests
```
To test only the multi-format pipeline:
```powershell
python -m tests.test_multiformat_pipeline
```
