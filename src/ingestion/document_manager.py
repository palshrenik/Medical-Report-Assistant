import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from src.chunking.chunk_text import chunk_document
from src.chunking.chunk_validator import validate_chunks
from src.document_processing.extractor import extract_document
from src.document_processing.format_detector import (
    FILE_TYPE_LABELS,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_EXTENSIONS_DISPLAY,
    get_base_file_type,
    is_supported_extension,
    validate_file_content,
)
from src.retrieval.document_context import (
    clear_document_selection,
    get_active_document,
)
from src.retrieval.search import model as embedding_model
from src.vector_store.qdrant_store import (
    delete_document_chunks,
    get_all_metadatas,
    upsert_chunks,
)


REPORTS_FOLDER = Path("data/raw/reports")
PROCESSED_FOLDER = Path("data/processed")
CHUNKS_FOLDER = PROCESSED_FOLDER / "chunks"
EMBEDDINGS_FOLDER = PROCESSED_FOLDER / "embeddings"
REGISTRY_PATH = PROCESSED_FOLDER / "document_registry.json"

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety limit


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _artifact_stem(doc_name):
    """
    Generate a collision-free artifact stem for processed/chunks/embeddings files.
    PDFs preserve their original stem for backward compatibility with existing artifacts;
    non-PDFs append `_<ext>` so e.g. report.pdf and report.docx never collide.
    """
    path = Path(doc_name)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return path.stem
    ext_tag = ext.lstrip(".") or "file"
    return f"{path.stem}_{ext_tag}"


def _resolve_processed_json_path(doc_name):
    primary = PROCESSED_FOLDER / f"{_artifact_stem(doc_name)}.json"
    if primary.exists():
        return primary
    legacy = PROCESSED_FOLDER / f"{Path(doc_name).stem}.json"
    if Path(doc_name).suffix.lower() == ".pdf" and legacy.exists():
        return legacy
    return primary


def validate_existing_document_filename(filename):
    """
    Validate any supported medical document filename for lookup/serve/delete
    without mutating spaces into underscores, while blocking path traversal.
    """
    if not filename or not isinstance(filename, str):
        raise ValueError("Filename is required.")

    cleaned = filename.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in (".", ".."):
        raise ValueError("Invalid filename.")

    if Path(cleaned).name != cleaned:
        raise ValueError("Invalid filename.")

    if not is_supported_extension(cleaned):
        raise ValueError(
            f"Unsupported file format. Supported formats: {SUPPORTED_EXTENSIONS_DISPLAY}."
        )

    return cleaned


def validate_existing_pdf_filename(filename):
    """
    Validate a PDF filename for lookup/serve/delete without mutating spaces
    into underscores, while still blocking path traversal.
    """
    if not filename or not isinstance(filename, str):
        raise ValueError("Filename is required.")

    cleaned = filename.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in (".", ".."):
        raise ValueError("Invalid filename.")

    if Path(cleaned).name != cleaned:
        raise ValueError("Invalid filename.")

    if Path(cleaned).suffix.lower() != ".pdf":
        raise ValueError("Only .pdf files are supported.")

    return cleaned


def sanitize_document_filename(filename):
    """
    Sanitize a user-supplied filename to prevent path traversal and
    enforce a supported medical document extension.
    """
    if not filename or not isinstance(filename, str):
        raise ValueError("Filename is required.")

    base_name = Path(filename).name.strip()
    if not base_name or base_name in (".", ".."):
        raise ValueError("Invalid filename.")

    ext = Path(base_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext or 'unknown'}'. "
            f"Supported formats: {SUPPORTED_EXTENSIONS_DISPLAY}."
        )

    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base_name).stem).strip("._")
    if not stem:
        stem = "uploaded_report"

    return f"{stem}{ext}"


def sanitize_pdf_filename(filename):
    """
    Sanitize a user-supplied filename to prevent path traversal and
    enforce a clean .pdf filename.
    """
    if not filename or not isinstance(filename, str):
        raise ValueError("Filename is required.")

    base_name = Path(filename).name.strip()
    if not base_name or base_name in (".", ".."):
        raise ValueError("Invalid filename.")

    if Path(base_name).suffix.lower() != ".pdf":
        raise ValueError("Only .pdf files are supported.")

    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base_name).stem).strip("._")
    if not stem:
        stem = "uploaded_report"

    return f"{stem}.pdf"


def compute_sha256(file_bytes):
    return hashlib.sha256(file_bytes).hexdigest()


def _load_registry():
    if not REGISTRY_PATH.exists():
        return {}

    try:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_registry(registry):
    PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=2, ensure_ascii=False)


def _get_vector_counts():
    """Return {document_name: {'chunk_count': int, 'document_type': str, ...}} from Qdrant."""

    metadatas = get_all_metadatas()
    summary = {}

    for meta in metadatas:
        if not meta:
            continue
        doc_name = meta.get("document_name")
        if not doc_name:
            continue
        entry = summary.setdefault(
            doc_name,
            {
                "chunk_count": 0,
                "document_type": meta.get("document_type", "Unknown"),
                "file_type": meta.get("file_type"),
                "file_extension": meta.get("file_extension"),
                "document_id": meta.get("document_id"),
            },
        )
        entry["chunk_count"] += 1
        if meta.get("document_type"):
            entry["document_type"] = meta["document_type"]
        if meta.get("file_type"):
            entry["file_type"] = meta["file_type"]
        if meta.get("file_extension"):
            entry["file_extension"] = meta["file_extension"]
        if meta.get("document_id"):
            entry["document_id"] = meta["document_id"]

    return summary


def list_managed_documents():
    """
    Return all known reports across all supported formats with synchronized
    status, type, file_type, page count, chunk count, extraction methods, and errors.
    """

    REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)
    registry = _load_registry()
    vector_summary = _get_vector_counts()

    raw_files = {
        file_path.name: file_path
        for file_path in sorted(REPORTS_FOLDER.iterdir(), key=lambda p: p.name.lower())
        if file_path.is_file() and is_supported_extension(file_path.name)
    }

    all_names = sorted(
        set(registry.keys()) | set(raw_files.keys()) | set(vector_summary.keys())
    )

    records = []
    registry_changed = False

    for doc_name in all_names:
        reg_entry = dict(registry.get(doc_name, {}))
        vector_entry = vector_summary.get(doc_name)
        raw_path = raw_files.get(doc_name)

        processed_json_path = _resolve_processed_json_path(doc_name)
        processed_meta = {}
        if processed_json_path.exists():
            try:
                with open(processed_json_path, "r", encoding="utf-8") as file:
                    processed_meta = json.load(file)
            except (json.JSONDecodeError, OSError):
                processed_meta = {}

        if raw_path and "file_hash" not in reg_entry:
            try:
                raw_bytes = raw_path.read_bytes()
                reg_entry["file_hash"] = compute_sha256(raw_bytes)
                reg_entry["file_size_bytes"] = len(raw_bytes)
                registry_changed = True
            except OSError:
                pass

        if vector_entry and vector_entry["chunk_count"] > 0:
            status = reg_entry.get("status")
            if status not in ("ready", "ocr_partial"):
                status = "ready"
            chunk_count = vector_entry["chunk_count"]
            document_type = (
                vector_entry.get("document_type")
                or processed_meta.get("document_type")
                or reg_entry.get("document_type", "Unknown")
            )
        elif reg_entry.get("status") == "failed":
            status = "failed"
            chunk_count = 0
            document_type = reg_entry.get("document_type", "Unknown")
        elif raw_path:
            status = "not_indexed"
            chunk_count = 0
            document_type = processed_meta.get(
                "document_type",
                reg_entry.get("document_type", "Unknown"),
            )
        else:
            # Orphan registry entry without raw file or chunks
            continue

        extraction_methods = reg_entry.get("extraction_methods") or [
            page.get("extraction_method", "unknown")
            for page in processed_meta.get("pages", [])
        ]

        if (
            status == "ready"
            and any(m in ("ocr_failed", "ocr_error") for m in extraction_methods)
        ):
            status = "ocr_partial"

        file_ext = (
            processed_meta.get("file_extension")
            or reg_entry.get("file_extension")
            or Path(doc_name).suffix.lower()
        )
        file_type = (
            (vector_entry or {}).get("file_type")
            or processed_meta.get("file_type")
            or reg_entry.get("file_type")
            or get_base_file_type(doc_name)
            or "unknown"
        )
        file_hash = reg_entry.get("file_hash", "")
        document_id = (
            (vector_entry or {}).get("document_id")
            or processed_meta.get("document_id")
            or reg_entry.get("document_id")
            or (file_hash[:16] if file_hash else "")
        )

        record = {
            "document_name": doc_name,
            "document_id": document_id,
            "document_type": document_type,
            "file_type": file_type,
            "file_type_label": FILE_TYPE_LABELS.get(file_type, file_type.upper()),
            "file_extension": file_ext,
            "total_pages": processed_meta.get(
                "total_pages",
                reg_entry.get("total_pages", 0),
            ),
            "chunk_count": chunk_count,
            "extraction_methods": extraction_methods,
            "status": status,
            "error_message": reg_entry.get("error_message", ""),
            "file_hash": file_hash,
            "file_size_bytes": reg_entry.get("file_size_bytes", 0),
            "has_raw_file": raw_path is not None,
            "has_pixel_data": bool(processed_meta.get("has_pixel_data", reg_entry.get("has_pixel_data", False))),
            "updated_at": reg_entry.get("updated_at", ""),
        }
        registry[doc_name] = record
        records.append(record)

    if registry_changed or set(registry.keys()) != set(r["document_name"] for r in records):
        _save_registry({r["document_name"]: r for r in records})

    return records


def _ingest_saved_document(file_path, file_hash, file_size_bytes, detected_file_type=None):
    """Run extraction, chunking, validation, embedding, and Qdrant upsert for any supported format."""

    registry = _load_registry()
    doc_name = file_path.name
    file_ext = file_path.suffix.lower()
    base_type = detected_file_type or get_base_file_type(doc_name) or "unknown"
    document_id = file_hash[:16] if file_hash else ""
    stem_key = _artifact_stem(doc_name)

    try:
        document = extract_document(file_path)
    except Exception as error:
        _delete_vector_chunks(doc_name)
        record = {
            "document_name": doc_name,
            "document_id": document_id,
            "document_type": "Unknown",
            "file_type": base_type,
            "file_type_label": FILE_TYPE_LABELS.get(base_type, base_type.upper()),
            "file_extension": file_ext,
            "total_pages": 0,
            "chunk_count": 0,
            "extraction_methods": [],
            "status": "failed",
            "error_message": f"Document extraction failed: {error}",
            "file_hash": file_hash,
            "file_size_bytes": file_size_bytes,
            "has_raw_file": True,
            "has_pixel_data": False,
            "updated_at": _utc_now_iso(),
        }
        registry[doc_name] = record
        _save_registry(registry)
        return {
            "status": "failed",
            "document_name": doc_name,
            "message": record["error_message"],
            "record": record,
        }

    document["document_id"] = document_id
    actual_file_type = document.get("file_type", base_type)
    actual_file_ext = document.get("file_extension", file_ext)

    extraction_methods = [
        page.get("extraction_method", "unknown")
        for page in document.get("pages", [])
    ]

    if not document.get("has_extractable_text"):
        _delete_vector_chunks(doc_name)
        if any(m in ("ocr_failed", "ocr_error") for m in extraction_methods):
            reason = (
                "No extractable text found and OCR failed or returned empty text. "
                "Ensure Tesseract OCR is installed or Gemini Vision OCR is configured for scanned documents."
            )
        else:
            reason = f"No extractable text or structured medical content found in {doc_name}."

        record = {
            "document_name": doc_name,
            "document_id": document_id,
            "document_type": document.get("document_type", "Unknown"),
            "file_type": actual_file_type,
            "file_type_label": FILE_TYPE_LABELS.get(actual_file_type, actual_file_type.upper()),
            "file_extension": actual_file_ext,
            "total_pages": document.get("total_pages", 0),
            "chunk_count": 0,
            "extraction_methods": extraction_methods,
            "status": "failed",
            "error_message": reason,
            "file_hash": file_hash,
            "file_size_bytes": file_size_bytes,
            "has_raw_file": True,
            "has_pixel_data": bool(document.get("has_pixel_data", False)),
            "updated_at": _utc_now_iso(),
        }
        registry[doc_name] = record
        _save_registry(registry)
        return {
            "status": "failed",
            "document_name": doc_name,
            "message": reason,
            "record": record,
        }

    PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)
    CHUNKS_FOLDER.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_FOLDER.mkdir(parents=True, exist_ok=True)

    processed_path = PROCESSED_FOLDER / f"{stem_key}.json"
    with open(processed_path, "w", encoding="utf-8") as file:
        json.dump(document, file, indent=4, ensure_ascii=False)

    chunks = chunk_document(
        document,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )
    chunk_errors = validate_chunks(chunks) if chunks else ["No chunks generated."]

    if chunk_errors:
        _delete_vector_chunks(doc_name)
        reason = f"Chunk validation failed: {chunk_errors[0]}"
        record = {
            "document_name": doc_name,
            "document_id": document_id,
            "document_type": document.get("document_type", "Unknown"),
            "file_type": actual_file_type,
            "file_type_label": FILE_TYPE_LABELS.get(actual_file_type, actual_file_type.upper()),
            "file_extension": actual_file_ext,
            "total_pages": document.get("total_pages", 0),
            "chunk_count": 0,
            "extraction_methods": extraction_methods,
            "status": "failed",
            "error_message": reason,
            "file_hash": file_hash,
            "file_size_bytes": file_size_bytes,
            "has_raw_file": True,
            "has_pixel_data": bool(document.get("has_pixel_data", False)),
            "updated_at": _utc_now_iso(),
        }
        registry[doc_name] = record
        _save_registry(registry)
        return {
            "status": "failed",
            "document_name": doc_name,
            "message": reason,
            "record": record,
        }

    chunks_path = CHUNKS_FOLDER / f"{stem_key}_chunks.json"
    with open(chunks_path, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding.tolist()

    embeddings_path = EMBEDDINGS_FOLDER / f"{stem_key}_chunks.json"
    with open(embeddings_path, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    _delete_vector_chunks(doc_name)

    upsert_chunks(chunks)

    partial_ocr = any(m in ("ocr_failed", "ocr_error") for m in extraction_methods)
    status = "ocr_partial" if partial_ocr else "ready"
    chunk_label = "chunk" if len(chunks) == 1 else "chunks"
    message = (
        f"Ingested {doc_name} ({len(chunks)} {chunk_label})."
        if not partial_ocr
        else f"Ingested {doc_name} ({len(chunks)} {chunk_label}), though OCR failed on one or more pages."
    )

    record = {
        "document_name": doc_name,
        "document_id": document_id,
        "document_type": document.get("document_type", "Unknown"),
        "file_type": actual_file_type,
        "file_type_label": FILE_TYPE_LABELS.get(actual_file_type, actual_file_type.upper()),
        "file_extension": actual_file_ext,
        "total_pages": document.get("total_pages", 0),
        "chunk_count": len(chunks),
        "extraction_methods": extraction_methods,
        "status": status,
        "error_message": message if partial_ocr else "",
        "file_hash": file_hash,
        "file_size_bytes": file_size_bytes,
        "has_raw_file": True,
        "has_pixel_data": bool(document.get("has_pixel_data", False)),
        "updated_at": _utc_now_iso(),
    }
    registry[doc_name] = record
    _save_registry(registry)

    return {
        "status": "success",
        "document_name": doc_name,
        "message": message,
        "record": record,
    }


def _ingest_saved_pdf(pdf_path, file_hash, file_size_bytes):
    """Backward-compatible alias for _ingest_saved_document."""
    return _ingest_saved_document(
        file_path=pdf_path,
        file_hash=file_hash,
        file_size_bytes=file_size_bytes,
        detected_file_type="pdf",
    )


def _delete_vector_chunks(document_name):
    delete_document_chunks(document_name)


def upload_and_ingest_document(
    filename,
    file_bytes,
    replace_existing=False,
):
    """
    Validate, check duplicates, save, and ingest an uploaded medical document
    in any supported format.
    """
    try:
        safe_name = sanitize_document_filename(filename)
    except ValueError as error:
        return {
            "status": "invalid_file",
            "document_name": str(filename or ""),
            "message": str(error),
            "record": None,
        }

    if not file_bytes or not isinstance(file_bytes, (bytes, bytearray)):
        return {
            "status": "invalid_file",
            "document_name": safe_name,
            "message": "Uploaded file is empty.",
            "record": None,
        }

    raw_bytes = bytes(file_bytes)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return {
            "status": "invalid_file",
            "document_name": safe_name,
            "message": "Uploaded file exceeds the 25 MB size limit.",
            "record": None,
        }

    try:
        detected_file_type = validate_file_content(safe_name, raw_bytes)
    except ValueError as error:
        return {
            "status": "invalid_file",
            "document_name": safe_name,
            "message": str(error),
            "record": None,
        }

    file_hash = compute_sha256(raw_bytes)
    existing_records = list_managed_documents()

    if not replace_existing:
        for existing in existing_records:
            if existing["document_name"] == safe_name:
                return {
                    "status": "duplicate",
                    "document_name": safe_name,
                    "message": (
                        f"A report named '{safe_name}' already exists. "
                        "Enable 'Replace existing' or remove the old report first."
                    ),
                    "record": existing,
                }
            if existing.get("file_hash") == file_hash:
                return {
                    "status": "duplicate",
                    "document_name": safe_name,
                    "message": (
                        f"This file has identical content to already uploaded "
                        f"report '{existing['document_name']}'."
                    ),
                    "record": existing,
                }

    REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)
    target_path = REPORTS_FOLDER / safe_name
    target_path.write_bytes(raw_bytes)

    return _ingest_saved_document(
        file_path=target_path,
        file_hash=file_hash,
        file_size_bytes=len(raw_bytes),
        detected_file_type=detected_file_type,
    )


def upload_and_ingest_pdf(
    filename,
    file_bytes,
    replace_existing=False,
):
    """
    Backward-compatible PDF-only upload wrapper.
    """
    try:
        sanitize_pdf_filename(filename)
    except ValueError as error:
        return {
            "status": "invalid_file",
            "document_name": str(filename or ""),
            "message": str(error),
            "record": None,
        }

    return upload_and_ingest_document(
        filename=filename,
        file_bytes=file_bytes,
        replace_existing=replace_existing,
    )


def reingest_document(document_name):
    """Re-run extraction and vector indexing for an existing report."""

    safe_name = validate_existing_document_filename(document_name)
    file_path = REPORTS_FOLDER / safe_name
    if not file_path.exists():
        return {
            "status": "not_found",
            "document_name": safe_name,
            "message": f"Raw file '{safe_name}' was not found in {REPORTS_FOLDER}.",
            "record": None,
        }

    raw_bytes = file_path.read_bytes()
    return _ingest_saved_document(
        file_path=file_path,
        file_hash=compute_sha256(raw_bytes),
        file_size_bytes=len(raw_bytes),
    )


def delete_document(document_name, delete_raw_file=True):
    """
    Remove a report from Qdrant, processed artifacts, active selection,
    and optionally the raw report file.
    """

    safe_name = validate_existing_document_filename(document_name)
    stem_key = _artifact_stem(safe_name)

    _delete_vector_chunks(safe_name)

    candidate_artifacts = [
        PROCESSED_FOLDER / f"{stem_key}.json",
        CHUNKS_FOLDER / f"{stem_key}_chunks.json",
        EMBEDDINGS_FOLDER / f"{stem_key}_chunks.json",
    ]
    if Path(safe_name).suffix.lower() == ".pdf":
        legacy_stem = Path(safe_name).stem
        candidate_artifacts.extend([
            PROCESSED_FOLDER / f"{legacy_stem}.json",
            CHUNKS_FOLDER / f"{legacy_stem}_chunks.json",
            EMBEDDINGS_FOLDER / f"{legacy_stem}_chunks.json",
        ])

    for artifact in candidate_artifacts:
        if artifact.exists():
            artifact.unlink()

    if delete_raw_file:
        raw_path = REPORTS_FOLDER / safe_name
        if raw_path.exists():
            raw_path.unlink()

    if get_active_document() == safe_name:
        clear_document_selection()

    registry = _load_registry()
    registry.pop(safe_name, None)
    _save_registry(registry)

    return {
        "status": "deleted",
        "document_name": safe_name,
        "message": f"Removed '{safe_name}' and its indexed chunks.",
    }


def get_document_details(document_name):
    """
    Return managed metadata and extracted page-by-page text for a report.
    """

    safe_name = validate_existing_document_filename(document_name)
    records = list_managed_documents()
    record = next((r for r in records if r.get("document_name") == safe_name), None)
    if record is None:
        return None

    processed_json_path = _resolve_processed_json_path(safe_name)
    pages = []
    if processed_json_path.exists():
        try:
            with open(processed_json_path, "r", encoding="utf-8") as file:
                processed_meta = json.load(file)
                pages = processed_meta.get("pages", []) or []
        except (json.JSONDecodeError, OSError):
            pages = []

    extracted_text = "\n\n".join(
        (page.get("text") or "").strip()
        for page in pages
        if (page.get("text") or "").strip()
    )

    return {
        "record": record,
        "pages": pages,
        "extracted_text": extracted_text,
    }
