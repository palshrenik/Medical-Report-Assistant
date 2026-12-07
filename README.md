# Medical Report Assistant

An AI-powered Retrieval-Augmented Generation (RAG) application that helps users understand uploaded medical PDF reports with traceable `[Source N]` citations, document separation safeguards, and a web interface.

## Key Features

- **PDF & Hybrid OCR Ingestion**: Extracts text from digital and scanned PDFs (`PyMuPDF` first, **Gemini Vision** OCR when online for higher accuracy on tables/handwriting, and local **Tesseract** `pytesseract` fallback when offline) with section-aware chunking (`src/chunking/chunk_text.py`) and chunk validation.
- **Document Classification & Management**: Classifies report types (`MRI Report`, `CT Report`, `Prescription`, `ECG Report`, `Laboratory Report`, etc.) and supports upload, duplicate detection, status tracking, re-ingestion, and deletion (`src/ingestion/document_manager.py`).
- **Precision Retrieval (Qdrant)**: Stores embeddings in Qdrant (`vector_store/qdrant_db`, or remote `QDRANT_URL`) with explicit document-type targeting (`MRI Report`, `CT Report`, `Prescription`), section-intent detection, typo tolerance (`difflib`), low-information boilerplate filtering, and active-document scoping (`src/vector_store/qdrant_store.py`, `src/retrieval/search.py`, `src/retrieval/document_context.py`).
- **Grounded RAG & Safety Guardrails**: Generates plain-language answers with `[Source N]` citations, citation existence checks, and model-assisted semantic grounding verification (`src/generation/rag_pipeline.py`) with Gemini primary (`gemini-3.8-flash`) and Groq fallback (`openai/gpt-oss-120b`) support (`src/generation/llm_client.py`).
- **Multi-Turn Conversation & Topic Switching**: Supports follow-up pronouns and report topic switches (e.g., MRI -> CT) while keeping conversation history strictly as context rather than medical evidence.
- **Web UI & FastAPI REST API**: FastAPI + Uvicorn backend (`src/web/server.py`) with interactive OpenAPI docs (`/docs`) and browser UI (`src/web/static/index.html`) for PDF upload, report library management, Q&A chat, clickable source cards with PDF page links, and `/health` monitoring.

## Quick Start (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env   # Add your GEMINI_API_KEY and GROQ_API_KEY (fallback)
python -m src.web.server
```

Then open `http://127.0.0.1:8000` in your browser. For CLI chat, run `python -m src.generation.rag_pipeline`.

## Testing & Evaluation

Run the full automated suite:

```powershell
python -m tests.run_all_tests
```

For full setup, backup guidance, and security controls, see [DEPLOYMENT.md](DEPLOYMENT.md).

## Medical Disclaimer

This project is intended for educational and report-understanding purposes only. It is **not** a diagnostic or clinical decision tool and does not replace qualified healthcare professionals.
