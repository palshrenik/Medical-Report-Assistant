import base64
import json
import os
import threading
from io import BytesIO
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

import uvicorn
from fastapi import FastAPI, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, ImageSequence
from pydantic import BaseModel, Field, StrictStr

from src.document_processing.dicom_extractor import render_dicom_preview_png
from src.document_processing.format_detector import (
    SUPPORTED_EXTENSIONS,
    is_supported_extension,
)
from src.generation.rag_pipeline import answer_question
from src.ingestion.document_manager import (
    MAX_UPLOAD_BYTES,
    REPORTS_FOLDER,
    delete_document,
    get_document_details,
    list_managed_documents,
    reingest_document,
    upload_and_ingest_document,
    validate_existing_document_filename,
    validate_existing_pdf_filename,
)
from src.retrieval.document_context import (
    clear_document_selection,
    get_active_document,
    select_document,
)
from src.vector_store.qdrant_store import count_chunks


STATIC_DIR = Path(__file__).resolve().parent / "static"
STATE_LOCK = threading.RLock()

app = FastAPI(
    title="Medical Report Assistant",
    description="Educational medical-report RAG assistant with citations.",
    version="2.0.0",
)


# ==========================================================
# REQUEST MODELS
# ==========================================================

class SelectDocumentRequest(BaseModel):
    document_name: Optional[StrictStr] = None


class ChatRequest(BaseModel):
    question: StrictStr = ""
    conversation_history: Optional[list[dict[str, Any]]] = None
    top_k: int = Field(default=4)
    active_document: Optional[StrictStr] = None


# ==========================================================
# MIDDLEWARE & EXCEPTION HANDLERS
# ==========================================================

@app.middleware("http")
async def security_and_logging_middleware(request: Request, call_next):
    try:
        response = await call_next(request)
    except Exception:
        response = JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "Internal server error."},
        )

    path = request.url.path
    print(f"[WEB] {request.method} {path} -> {response.status_code}")

    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "no-referrer"
    if path.startswith("/api/") or path == "/health":
        response.headers["Cache-Control"] = "no-store"

    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": "Invalid request payload.", "details": exc.errors()},
    )


# ==========================================================
# UI & HEALTH ENDPOINTS
# ==========================================================

@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"error": "UI file missing."},
        )
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@app.get("/health")
def health_check():
    with STATE_LOCK:
        docs_count = (
            sum(
                1
                for f in REPORTS_FOLDER.iterdir()
                if f.is_file() and is_supported_extension(f.name)
            )
            if REPORTS_FOLDER.exists()
            else 0
        )
        chunk_count = count_chunks()
    return {
        "status": "ok",
        "documents_count": docs_count,
        "chunks_count": chunk_count,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS.keys()),
    }


# ==========================================================
# DOCUMENT MANAGEMENT ENDPOINTS
# ==========================================================

@app.get("/api/documents")
def get_documents():
    with STATE_LOCK:
        documents = list_managed_documents()
        active_document = get_active_document()
    return {
        "documents": documents,
        "active_document": active_document,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS.keys()),
    }


@app.post("/api/documents/upload")
async def upload_document(
    request: Request,
    filename: str = Query(default=""),
    replace: bool = Query(default=False),
):
    content_type = (request.headers.get("content-type") or "").lower()
    replace_flag = replace
    target_filename = filename
    file_bytes = b""

    if "multipart/form-data" in content_type:
        form = await request.form()
        try:
            uploaded = form.get("file")
            if uploaded is None or not hasattr(uploaded, "read"):
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"status": "invalid_file", "message": "Missing 'file' upload field."},
                )
            target_filename = target_filename or getattr(uploaded, "filename", "") or ""
            replace_form = form.get("replace")
            if isinstance(replace_form, str):
                replace_flag = replace_form.lower() == "true"
            file_bytes = await uploaded.read()
            if len(file_bytes) > MAX_UPLOAD_BYTES:
                return JSONResponse(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    content={"status": "invalid_file", "message": "Uploaded file exceeds the 25 MB size limit."},
                )
        finally:
            await form.close()

    elif "application/json" in content_type:
        raw_body = await request.body()
        if len(raw_body) > MAX_UPLOAD_BYTES * 2:
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"status": "invalid_file", "message": "Request body exceeds maximum size."},
            )
        try:
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON payload must be an object.")
            target_filename = payload.get("filename", "")
            b64_data = payload.get("content_base64", "")
            replace_flag = bool(payload.get("replace_existing", replace_flag))
            file_bytes = base64.b64decode(b64_data, validate=True)
        except Exception:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"status": "invalid_file", "message": "Invalid base64 JSON upload payload."},
            )

    else:
        header_name = request.headers.get("x-filename")
        if header_name:
            target_filename = unquote(header_name)
        else:
            target_filename = unquote(target_filename)

        content_length_raw = request.headers.get("content-length")
        if content_length_raw:
            try:
                if int(content_length_raw) > MAX_UPLOAD_BYTES:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"status": "invalid_file", "message": "Uploaded file exceeds the 25 MB size limit."},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"status": "invalid_file", "message": "Invalid Content-Length header."},
                )

        file_bytes = await request.body()
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"status": "invalid_file", "message": "Uploaded file exceeds the 25 MB size limit."},
            )

    with STATE_LOCK:
        result = upload_and_ingest_document(
            filename=target_filename,
            file_bytes=file_bytes,
            replace_existing=replace_flag,
        )

    status_map = {
        "success": status.HTTP_200_OK,
        "duplicate": status.HTTP_409_CONFLICT,
        "invalid_file": status.HTTP_400_BAD_REQUEST,
        "failed": status.HTTP_422_UNPROCESSABLE_CONTENT,
    }
    return JSONResponse(
        status_code=status_map.get(result["status"], status.HTTP_200_OK),
        content=result,
    )


@app.post("/api/documents/select")
def select_active_document(payload: SelectDocumentRequest):
    document_name = payload.document_name
    with STATE_LOCK:
        if not document_name:
            clear_document_selection()
            return {
                "active_document": None,
                "message": "Searching across all reports.",
            }

        try:
            selected = select_document(document_name)
        except ValueError as error:
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={"error": str(error)},
            )

    return {
        "active_document": selected,
        "message": f"Focused on {selected}.",
    }


@app.post("/api/documents/{document_name:path}/reingest")
def reingest_report(document_name: str):
    if "/" in document_name or "\\" in document_name:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "Invalid document path."},
        )

    try:
        with STATE_LOCK:
            result = reingest_document(document_name)
    except ValueError as error:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": str(error)},
        )

    status_code = status.HTTP_200_OK if result["status"] == "success" else status.HTTP_400_BAD_REQUEST
    if result["status"] == "not_found":
        status_code = status.HTTP_404_NOT_FOUND
    return JSONResponse(status_code=status_code, content=result)


@app.get("/api/documents/{document_name:path}/details")
def get_report_details(document_name: str):
    if "/" in document_name or "\\" in document_name:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "Invalid document path."},
        )

    try:
        with STATE_LOCK:
            details = get_document_details(document_name)
    except ValueError as error:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": str(error)},
        )

    if details is None:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"error": "Report not found."},
        )

    return details


@app.get("/api/documents/{document_name:path}/pdf")
def get_document_pdf(document_name: str):
    if "/" in document_name or "\\" in document_name:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "Invalid document path."},
        )

    try:
        safe_name = validate_existing_pdf_filename(document_name)
    except ValueError as error:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": str(error)},
        )

    pdf_path = REPORTS_FOLDER / safe_name
    if not pdf_path.exists():
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"error": "PDF not found."},
        )

    return Response(
        content=pdf_path.read_bytes(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
    )


@app.get("/api/documents/{document_name:path}/file")
def get_document_file(document_name: str):
    """Serve any supported raw document safely for viewing (PDF/images) or download."""
    if "/" in document_name or "\\" in document_name:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "Invalid document path."},
        )

    try:
        safe_name = validate_existing_document_filename(document_name)
    except ValueError as error:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": str(error)},
        )

    file_path = REPORTS_FOLDER / safe_name
    if not file_path.exists():
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"error": "Document file not found."},
        )

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return Response(
            content=file_path.read_bytes(),
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
        )
    if ext in (".jpg", ".jpeg"):
        return Response(
            content=file_path.read_bytes(),
            media_type="image/jpeg",
            headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
        )
    if ext == ".png":
        return Response(
            content=file_path.read_bytes(),
            media_type="image/png",
            headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
        )

    # Serve HTML/XML/JSON/HL7/TXT/DOCX/DOC/TIFF/DICOM as downloads with safe MIME types
    return Response(
        content=file_path.read_bytes(),
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


@app.get("/api/documents/{document_name:path}/preview")
def get_document_image_preview(document_name: str, page: int = Query(default=1, ge=1)):
    """Render a browser-friendly PNG/JPEG preview for images, multi-page TIFFs, and DICOMs."""
    if "/" in document_name or "\\" in document_name:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "Invalid document path."},
        )

    try:
        safe_name = validate_existing_document_filename(document_name)
    except ValueError as error:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": str(error)},
        )

    file_path = REPORTS_FOLDER / safe_name
    if not file_path.exists():
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"error": "Document file not found."},
        )

    ext = file_path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return Response(content=file_path.read_bytes(), media_type="image/jpeg")
    if ext == ".png":
        return Response(content=file_path.read_bytes(), media_type="image/png")
    if ext in (".tiff", ".tif"):
        try:
            with Image.open(file_path) as img:
                frames = list(ImageSequence.Iterator(img))
                idx = min(max(page - 1, 0), len(frames) - 1)
                buf = BytesIO()
                frames[idx].convert("RGB").save(buf, format="PNG")
                return Response(content=buf.getvalue(), media_type="image/png")
        except Exception as error:
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                content={"error": f"Unable to render TIFF preview: {error}"},
            )
    if ext == ".dcm":
        try:
            png_bytes = render_dicom_preview_png(file_path)
            if not png_bytes:
                return JSONResponse(
                    status_code=status.HTTP_404_NOT_FOUND,
                    content={"error": "This DICOM file contains metadata only (no pixel image data)."},
                )
            return Response(content=png_bytes, media_type="image/png")
        except Exception as error:
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                content={"error": f"Unable to render DICOM preview: {error}"},
            )

    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": "Image preview is only available for image and DICOM files."},
    )


@app.delete("/api/documents/{document_name:path}")
def remove_document(document_name: str):
    if "/" in document_name or "\\" in document_name:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "Invalid document path."},
        )

    try:
        with STATE_LOCK:
            result = delete_document(document_name, delete_raw_file=True)
    except ValueError as error:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": str(error)},
        )
    return result


# ==========================================================
# CHAT ENDPOINT
# ==========================================================

@app.post("/api/chat")
def chat_endpoint(payload: ChatRequest):
    top_k = payload.top_k if 1 <= payload.top_k <= 10 else 4

    with STATE_LOCK:
        if payload.active_document is not None:
            if payload.active_document == "":
                clear_document_selection()
            else:
                try:
                    select_document(payload.active_document)
                except ValueError as error:
                    return JSONResponse(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        content={"error": str(error)},
                    )

        return answer_question(
            question=payload.question,
            top_k=top_k,
            conversation_history=payload.conversation_history,
        )


def run_server():
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    print(f"Medical Report Assistant UI running at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, access_log=False)


if __name__ == "__main__":
    run_server()
