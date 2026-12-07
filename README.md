# Medical Report Assistant

An AI-powered Retrieval-Augmented Generation (RAG) application that helps users upload, organize, and understand medical PDF reports in plain language with traceable `[Source N]` citations, strict document-separation safeguards, and a FastAPI web interface.

> [!WARNING]
> **Medical Disclaimer:** Medical Report Assistant is intended for **educational and report-understanding purposes only**. It is **not** a diagnostic or clinical decision tool and must not be used to diagnose conditions, prescribe treatments, or replace qualified healthcare professionals.

---

## Table of Contents

- [Key Features](#key-features)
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

- **Hybrid PDF & OCR Extraction (`src/document_processing/pdf_extractor.py`)**
  - Extracts text from digital PDFs using **PyMuPDF** (`pymupdf`) first.
  - Falls back to **Gemini Vision OCR** when online for higher accuracy on scanned tables, skewed pages, and handwriting (`USE_GEMINI_OCR=true`).
  - Automatically falls back to local **Tesseract OCR** (`pytesseract`) when offline or when Gemini Vision OCR is unavailable.
- **Automatic Report Classification (`src/document_understanding/document_classifier.py`)**
  - Classifies documents into categories including `MRI Report`, `CT Report`, `X-Ray Report`, `Ultrasound Report`, `Laboratory Report`, `ECG Report`, `Echocardiography Report`, `Prescription`, `Discharge Summary`, `Admission Summary`, and `Pathology Report`.
- **Section-Aware Chunking & Validation (`src/chunking/`)**
  - Splits cleaned report text into overlapping chunks (`CHUNK_SIZE = 200`, `CHUNK_OVERLAP = 40`) while preserving section metadata and validating chunk integrity.
- **Precision Vector Retrieval with Qdrant (`src/vector_store/`, `src/retrieval/`)**
  - Embeds chunks using `all-MiniLM-L6-v2` (384 dimensions) and stores them in **Qdrant** (`medical_reports` collection; local persistent `vector_store/qdrant_db` by default or remote via `QDRANT_URL`).
  - Supports active-document scoping, explicit document-type filtering, section-intent detection, typo tolerance, and boilerplate filtering.
- **Grounded RAG & Safety Guardrails (`src/generation/rag_pipeline.py`)**
  - Generates answers strictly grounded in retrieved report chunks with `[Source N]` citations.
  - Validates citation existence and performs semantic grounding verification before returning answers.
  - Supports multi-turn follow-ups, report topic switching (e.g., MRI to CT), and multi-report comparisons while keeping conversation history separated from medical evidence.
- **Resilient Multi-Model LLM Fallback (`src/generation/llm_client.py`)**
  - Uses **Gemini** (`gemini-3.8-flash`, then `gemini-3.5-flash-lite`) as primary models and automatically falls back to **Groq** (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) with per-model cooldown tracking on rate limits or outages.
- **Document Management & Web UI (`src/ingestion/document_manager.py`, `src/web/`)**
  - Browser interface (`src/web/static/index.html`) for uploading PDFs, managing the report library, switching active reports, chatting with clickable source cards, and viewing PDF pages.

---

## Architecture

```mermaid
flowchart LR
    A["PDF Upload / Batch Folder"] --> B["PDF Extractor (PyMuPDF -> Gemini Vision OCR -> Tesseract)"]
    B --> C["Text Cleaner & Classifier"]
    C --> D["Section-Aware Chunker & Validator"]
    D --> E["SentenceTransformer (all-MiniLM-L6-v2)"]
    E --> F["Qdrant Vector Store (medical_reports)"]

    Q["User Question (Web UI / CLI)"] --> R["Retrieval & Document Context Scoping"]
    F --> R
    R --> G["Grounded Prompt Builder"]
    G --> L["LLM Client (Gemini Primary -> Groq Fallback)"]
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
│   │   ├── chunk_text.py               # Section-aware text chunking
│   │   └── chunk_validator.py          # Chunk quality and metadata validation
│   ├── document_processing/
│   │   ├── pdf_extractor.py            # PyMuPDF + Gemini Vision + Tesseract OCR pipeline
│   │   └── text_cleaner.py             # Extracted text normalization
│   ├── document_understanding/
│   │   └── document_classifier.py      # Rule-based medical document type classifier
│   ├── generation/
│   │   ├── llm_client.py               # Gemini & Groq clients with cooldown/fallback
│   │   └── rag_pipeline.py             # RAG orchestration, citations, grounding check, CLI
│   ├── ingestion/
│   │   ├── document_manager.py         # Upload validation, SHA-256 dedup, registry, delete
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
    └── test_*.py                       # Unit, retrieval, OCR, fallback, and E2E web tests
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend & API** | FastAPI (`0.165.1`), Uvicorn (`0.55.0`), Pydantic, `python-multipart` |
| **PDF & OCR** | PyMuPDF (`2.2`), `pytesseract` (`0.3.13`), Pillow (`13.0.0`), Gemini Vision |
| **Embeddings & Vector DB** | `sentence-transformers` (`6.3.0`, `all-MiniLM-L6-v2`), `qdrant-client` (`1.20.0`) |
| **LLM Providers** | Google GenAI SDK (`google-genai==3.6.1`), Groq Chat Completions via `httpx` (`0.29.0`) |
| **Configuration** | `python-dotenv` (`1.2.4`) |

---

## Getting Started

### Prerequisites

- **Python 3.10+** (recommended)
- At least one LLM API key: **Gemini API key** (`GEMINI_API_KEY`) and/or **Groq API key** (`GROQ_API_KEY`)
- **Tesseract OCR** *(optional)* — required only if you want offline OCR fallback for scanned image PDFs (`tesseract.exe` in `PATH`)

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

### 2. Batch Ingest Local PDFs (Optional)

Place PDF files in `data/raw/reports/` and run:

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
| `GET` | `/health` | Returns server status, ingested PDF count, and indexed chunk count |
| `GET` | `/api/documents` | Lists managed reports and metadata |
| `POST` | `/api/documents/upload` | Uploads, validates, deduplicates, and ingests a PDF report (max 25 MB) |
| `POST` | `/api/documents/select` | Sets or clears the active report scope for retrieval |
| `POST` | `/api/documents/{document_name}/reingest` | Re-extracts, re-chunks, and re-indexes an existing report |
| `GET` | `/api/documents/{document_name}/details` | Returns stored document details and metadata |
| `GET` | `/api/documents/{document_name}/pdf` | Serves the stored PDF file for in-browser viewing |
| `DELETE` | `/api/documents/{document_name}` | Deletes a report, its processed artifacts, and its Qdrant chunks |
| `POST` | `/api/chat` | Runs RAG Q&A with optional `conversation_history`, `top_k`, and `active_document` |

---

## Testing & Evaluation

Run the full automated test and retrieval evaluation suite:

```powershell
python -m tests.run_all_tests
```

This runs deterministic unit tests, OCR fallback tests, LLM fallback tests, grounding & citation verification checks, multi-turn conversation robustness tests, end-to-end FastAPI workflow tests, and the 10-query retrieval evaluation benchmark (`Precision@3`, `Recall@3`, `MRR`, `Hit Rate@3`).

---

## Security & Privacy Controls

- **Secrets isolation:** `.env` is ignored via `.gitignore`; only `.env.example` belongs in source control.
- **Private medical data isolation:** `data/raw/`, `data/processed/`, and `/vector_store/` are gitignored so personal medical reports and local vector databases are never committed.
- **Upload validation:** Enforces `.pdf` extension, `%PDF-` header signature, path-traversal sanitization, 25 MB max file size (`MAX_UPLOAD_BYTES`), and SHA-256 duplicate detection.
- **HTTP security & logging hygiene:** Sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/api/*` and `/health`, while logging only HTTP method, route path, and status code without medical text or API keys.

For operational and backup guidance, see [DEPLOYMENT.md](DEPLOYMENT.md).
