# Medical Report Assistant

An AI-powered Retrieval-Augmented Generation (RAG) application that helps users upload, organize, and understand medical reports across multiple file formats in plain language with traceable `[Source N]` citations, strict document-separation safeguards, and a FastAPI web interface.

> [!WARNING]
> **Medical Disclaimer:** Medical Report Assistant is intended for **educational and report-understanding purposes only**. It is **not** a diagnostic or clinical decision tool and must not be used to diagnose conditions, prescribe treatments, or replace qualified healthcare professionals.

---

## Table of Contents

- [Key Features](#key-features)
- [Supported File Formats](#supported-file-formats)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [Usage](#usage)
- [REST API Reference](#rest-api-reference)
- [Testing & Evaluation](#testing--evaluation)
- [Security & Privacy Controls](#security--privacy-controls)

---

## Key Features

- **Multi-Format Medical Document Extraction (`src/document_processing/`)**
  - **Unified Dispatcher (`extractor.py`) & Validator (`format_detector.py`):** Validates extensions, magic bytes/signatures, encryption/password-protection, and file size (max 25 MB) before routing each file to its format extractor.
  - **PDF & Hybrid OCR (`pdf_extractor.py`, `image_extractor.py`):** Extracts digital PDF text with **PyMuPDF** (`pymupdf`) first, then runs **Gemini Vision OCR** (`USE_GEMINI_OCR=true`) or local **Tesseract OCR** (`pytesseract`) on scanned PDFs, `.jpg`, `.jpeg`, `.png`, and multi-page `.tiff`/`.tif` images.
  - **Word, Web & Text (`office_and_text_extractor.py`):** Extracts ordered paragraphs and tables from `.docx` (`python-docx`) and `.doc` (OLE2 binary via `olefile`, plus RTF/HTML-wrapped `.doc`), readable text and tables from `.html` (`beautifulsoup4`), and plain text from `.txt`.
  - **DICOM Metadata & Preview (`dicom_extractor.py`):** Extracts study, patient, acquisition, comment, and Structured Report metadata from `.dcm` files (`pydicom`) and renders visual PNG previews when `PixelData` is present (without claiming automated diagnostic pixel interpretation).
  - **Structured Clinical Records (`structured_extractor.py`):** Parses `.hl7` (HL7 v2 messages), `.xml` (generic medical XML, HL7 CDA/C-CDA XML, and FHIR XML via `defusedxml`), and FHIR `.json` (`Bundle` and resource objects) while preserving clinical structure, values, units, and reference intervals.
- **Automatic Report Classification (`src/document_understanding/document_classifier.py`)**
  - Classifies documents into categories including `MRI Report`, `CT Report`, `X-Ray Report`, `Ultrasound Report`, `Laboratory Report`, `ECG Report`, `Echocardiography Report`, `Prescription`, `Discharge Summary`, `Admission Summary`, `Pathology Report`, `DICOM Study`, `HL7 Clinical Message`, and FHIR/CDA types.
- **Section-Aware Chunking & Validation (`src/chunking/`)**
  - Splits cleaned report text into overlapping chunks (`CHUNK_SIZE = 200`, `CHUNK_OVERLAP = 40`) while preserving `document_name`, `document_type`, `file_type`, `file_extension`, `document_id`, and `page_number` metadata.
- **Precision Vector Retrieval with Qdrant (`src/vector_store/`, `src/retrieval/`)**
  - Embeds chunks using `all-MiniLM-L6-v2` (384 dimensions) and stores them in **Qdrant** (`medical_reports` collection; local persistent `vector_store/qdrant_db` by default or remote via `QDRANT_URL`).
  - Supports active-document scoping, explicit document-type filtering, section-intent detection, typo tolerance, and boilerplate filtering.
- **Grounded RAG & Safety Guardrails (`src/generation/rag_pipeline.py`)**
  - Generates answers strictly grounded in retrieved report chunks with `[Source N]` citations.
  - Validates citation existence and performs semantic grounding verification before returning answers.
  - Supports multi-turn follow-ups, report topic switching, and multi-report comparisons while keeping conversation history separated from medical evidence.
- **Resilient Multi-Model LLM Fallback (`src/generation/llm_client.py`)**
  - Uses **Gemini** (`gemini-3.8-flash`, then `gemini-3.5-flash-lite`) as primary models and automatically falls back to **Groq** (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) with per-model cooldown tracking on rate limits or outages.
- **Document Management & Web UI (`src/ingestion/document_manager.py`, `src/web/`)**
  - Browser interface (`src/web/static/index.html`) supporting multi-file drag-and-drop uploads across all supported formats, per-file upload progress, Key Findings & Biomarkers extraction with range status badges, extracted/PDF/image previews, and clickable source cards.

---

## Supported File Formats

| Category | Extensions | Extraction Method |
| :--- | :--- | :--- |
| **PDF** | `.pdf` | PyMuPDF digital text + Gemini Vision / Tesseract OCR fallback |
| **Images & Scans** | `.jpg`, `.jpeg`, `.png`, `.tiff`, `.tif` | Hybrid OCR (Gemini Vision OCR -> Tesseract OCR, multi-page TIFF supported) |
| **Word Documents** | `.docx`, `.doc` | Ordered paragraphs & tables (`python-docx`, OLE2 `olefile`, RTF/HTML `.doc`) |
| **Web & Text** | `.html`, `.txt` | `BeautifulSoup` text/table extraction (scripts stripped), UTF-8/cp1252 text |
| **Medical Imaging** | `.dcm` | `pydicom` metadata & Structured Report extraction + PNG pixel preview |
| **Structured Clinical** | `.hl7`, `.xml`, `.json` (FHIR) | HL7 v2 parser, safe XML / CDA / FHIR XML (`defusedxml`), FHIR JSON parser |

---

## Architecture

```mermaid
flowchart LR
    A["Multi-Format Upload / Batch Folder"] --> B["Validator & Format Detector"]
    B --> C["Format Extractors (PDF / OCR / Word / HTML / TXT / DICOM / HL7 / XML / FHIR)"]
    C --> D["Text Cleaner & Classifier"]
    D --> E["Section-Aware Chunker & Validator"]
    E --> F["SentenceTransformer (all-MiniLM-L6-v2)"]
    F --> G["Qdrant Vector Store (medical_reports)"]

    Q["User Question (Web UI / CLI)"] --> R["Retrieval & Document Context Scoping"]
    G --> R
    R --> P["Grounded Prompt Builder"]
    P --> L["LLM Client (Gemini Primary -> Groq Fallback)"]
    L --> V["Citation & Grounding Verifier"]
    V --> O["Plain-Language Answer + [Source N] Citations"]
```

---

## Project Structure

```text
Medical-Report-Assistant/
├── .env.example                        # Template for API keys and runtime configuration
├── .gitignore                          # Excludes .env, private medical data, vector DB, venv
├── DEPLOYMENT.md                       # Local setup, security, and backup guide
├── requirements.txt                    # Pinned Python dependencies
├── src/
│   ├── chunking/
│   │   ├── chunk_text.py               # Section-aware text chunking + format/document metadata
│   │   └── chunk_validator.py          # Chunk quality and metadata validation
│   ├── document_processing/
│   │   ├── dicom_extractor.py          # DICOM metadata extraction & PNG preview renderer
│   │   ├── extractor.py                # Unified multi-format extraction dispatcher
│   │   ├── format_detector.py          # Extension, signature, encryption & content validator
│   │   ├── image_extractor.py          # JPG/PNG/multi-page TIFF OCR extractor
│   │   ├── office_and_text_extractor.py# DOCX, DOC (OLE2/RTF/HTML), HTML, and TXT extractors
│   │   ├── pdf_extractor.py            # PyMuPDF + Gemini Vision + Tesseract OCR pipeline
│   │   ├── structured_extractor.py     # HL7 v2, XML/CDA/FHIR XML, and FHIR JSON extractors
│   │   └── text_cleaner.py             # Extracted text normalization
│   ├── document_understanding/
│   │   └── document_classifier.py      # Rule-based medical document type classifier
│   ├── generation/
│   │   ├── llm_client.py               # Gemini & Groq clients with cooldown/fallback
│   │   └── rag_pipeline.py             # RAG orchestration, citations, grounding check, CLI
│   ├── ingestion/
│   │   ├── document_manager.py         # Multi-format validation, SHA-256 dedup, registry, delete
│   │   └── ingest_documents.py         # Batch ingestion from data/raw/reports/
│   ├── retrieval/
│   │   ├── document_context.py         # Active document selection state
│   │   └── search.py                   # Qdrant search, filtering, and reranking
│   ├── vector_store/
│   │   └── qdrant_store.py             # Qdrant client, collection setup, upsert/delete
│   └── web/
│       ├── server.py                   # FastAPI server, security middleware, REST API
│       └── static/
│           └── index.html              # Single-page web UI
└── tests/
    ├── run_all_tests.py                # Unified automated test & evaluation runner
    ├── evaluation/                     # Retrieval evaluation dataset and metrics (P@3, R@3, MRR)
    └── test_*.py                       # Unit, multi-format, retrieval, OCR, fallback, & E2E tests
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend & API** | FastAPI (`0.165.1`), Uvicorn (`0.55.0`), Pydantic, `python-multipart` |
| **PDF & Image OCR** | PyMuPDF (`2.2`), `pytesseract` (`0.3.13`), Pillow (`13.0.0`), Gemini Vision |
| **Office, Web & Structured** | `python-docx` (`1.2.0`), `olefile` (`0.47`), `beautifulsoup4` (`4.15.0`), `pydicom` (`3.0.2`), `defusedxml` (`0.7.1`) |
| **Embeddings & Vector DB** | `sentence-transformers` (`6.3.0`, `all-MiniLM-L6-v2`), `qdrant-client` (`1.20.0`) |
| **LLM Providers** | Google GenAI SDK (`google-genai==3.6.1`), Groq Chat Completions via `httpx` (`0.29.0`) |
| **Configuration** | `python-dotenv` (`1.2.4`) |

---

## Getting Started

### Prerequisites

- **Python 3.10+** (recommended)
- At least one LLM API key: **Gemini API key** (`GEMINI_API_KEY`) and/or **Groq API key** (`GROQ_API_KEY`)
- **Tesseract OCR** *(optional)* — required for offline OCR fallback on scanned PDFs and image reports (`.jpg`, `.jpeg`, `.png`, `.tiff`, `.tif`) with `tesseract.exe` in `PATH`

### Installation (Windows PowerShell)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/palshrenik/Medical-Report-Assistant.git
   cd Medical-Report-Assistant
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and add your real `GEMINI_API_KEY` and/or `GROQ_API_KEY`. Never commit `.env` to git.

---

## Environment Variables

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GEMINI_API_KEY` | Recommended | — | Primary Google Gemini API key (used for generation and Gemini Vision OCR) |
| `GROQ_API_KEY` | Recommended | — | Fallback Groq API key used if Gemini is unavailable or rate-limited |
| `GEMINI_FALLBACK_MODEL` | No | `gemini-3.5-flash-lite` | Secondary Gemini model before failing over to Groq |
| `GROQ_FALLBACK_MODEL` | No | `openai/gpt-oss-120b` | Primary Groq fallback model |
| `HOST` | No | `127.0.0.1` | Host interface for the FastAPI/Uvicorn server |
| `PORT` | No | `8000` | Port for the FastAPI/Uvicorn server |
| `QDRANT_URL` | No | Local disk (`vector_store/qdrant_db`) | Remote Qdrant server URL (if using Qdrant Cloud/Docker) |
| `QDRANT_API_KEY` | No | — | API key for remote Qdrant instances |
| `USE_GEMINI_OCR` | No | `true` | Set to `false` to disable Gemini Vision OCR and force local Tesseract OCR |
| `HF_TOKEN` | No | — | Optional Hugging Face token to suppress rate-limit warnings when downloading `all-MiniLM-L6-v2` |

---

## Usage

### 1. Run the Web UI & API Server

```powershell
python -m src.web.server
```

- **Web Interface:** `http://127.0.0.1:8000`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

### 2. Batch Ingest Local Reports (Optional)

Place any supported medical report files in `data/raw/reports/` and run:

```powershell
python -m src.ingestion.ingest_documents
```

### 3. Run the Interactive CLI Chat (Optional)

```powershell
python -m src.generation.rag_pipeline
```

CLI commands: `/reset` clears conversation history, `/exit` ends the session.

---

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the web UI (`src/web/static/index.html`) |
| `GET` | `/health` | Returns server status, ingested report count, indexed chunk count, and supported extensions |
| `GET` | `/api/documents` | Lists managed reports, metadata, and supported extensions |
| `POST` | `/api/documents/upload` | Uploads, validates, deduplicates, and ingests any supported report format (max 25 MB) |
| `POST` | `/api/documents/select` | Sets or clears the active report scope for retrieval |
| `POST` | `/api/documents/{document_name}/reingest` | Re-extracts, re-chunks, and re-indexes an existing report |
| `GET` | `/api/documents/{document_name}/details` | Returns stored document details, page text, and metadata |
| `GET` | `/api/documents/{document_name}/pdf` | Serves a stored PDF file for inline in-browser viewing |
| `GET` | `/api/documents/{document_name}/file` | Serves stored images inline or downloads other report formats safely as attachments |
| `GET` | `/api/documents/{document_name}/preview` | Renders browser-friendly PNG/JPEG previews for `.jpg`, `.jpeg`, `.png`, `.tiff`/`.tif`, and `.dcm` (with pixel data) |
| `DELETE` | `/api/documents/{document_name}` | Deletes a report, its processed artifacts, and its Qdrant chunks |
| `POST` | `/api/chat` | Runs RAG Q&A with optional `conversation_history`, `top_k`, and `active_document` |

---

## Testing & Evaluation

Run the automated test suite (ensure the web server is stopped first so local Qdrant storage is unlocked):

```powershell
python -m tests.run_all_tests
```

Or run the dedicated multi-format end-to-end suite directly:

```powershell
python -m tests.test_multiformat_pipeline
```

This runs unit tests, multi-format extraction & Q&A tests across all 14 supported extensions, OCR fallback tests, LLM fallback tests, grounding & citation verification checks, document-management tests, and FastAPI end-to-end tests. Legacy corpus evaluation suites in `tests/run_all_tests.py` run automatically when the optional sample PDFs (`sample_mri_report.pdf`, `sample_multipage_report.pdf`, `sample_scanned_report.pdf`, `sample_prescription.pdf`) are indexed.

---

## Security & Privacy Controls

- **Secrets isolation:** `.env` is ignored via `.gitignore`; only `.env.example` belongs in source control.
- **Private medical data isolation:** `data/raw/`, `data/processed/`, and `/vector_store/` are gitignored so personal medical reports and local vector databases are never committed.
- **Upload & serving safeguards:** Validates extensions, magic bytes/signatures, password-protection/encryption, XML safety (`defusedxml`), path-traversal sanitization, 25 MB max file size (`MAX_UPLOAD_BYTES`), and SHA-256 duplicate detection. Uploaded `.html`/`.xml` files are served as `application/octet-stream` attachments on `/file` to prevent in-browser script execution.
- **HTTP security & logging hygiene:** Sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/api/*` and `/health`, while logging only HTTP method, route path, and status code without medical text or API keys.

For operational and backup guidance, see [DEPLOYMENT.md](DEPLOYMENT.md).
