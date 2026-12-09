from pathlib import Path

from src.document_processing.dicom_extractor import extract_dicom
from src.document_processing.format_detector import (
    SUPPORTED_EXTENSIONS,
    validate_file_content,
)
from src.document_processing.image_extractor import extract_image
from src.document_processing.office_and_text_extractor import (
    extract_doc,
    extract_docx,
    extract_html,
    extract_txt,
)
from src.document_processing.pdf_extractor import extract_pdf
from src.document_processing.structured_extractor import (
    extract_fhir_json,
    extract_hl7,
    extract_xml,
)


def extract_document(file_path):
    """
    Unified multi-format extraction dispatcher.
    Validates extension and signature, routes to the appropriate format extractor,
    and returns a standardized document dictionary compatible with the RAG pipeline.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {ext or 'unknown'}")

    raw_bytes = path.read_bytes()
    detected_type = validate_file_content(path.name, raw_bytes)

    if ext == ".pdf":
        result = extract_pdf(path)
    elif ext in (".jpg", ".jpeg", ".png", ".tiff", ".tif"):
        result = extract_image(path)
    elif ext == ".docx":
        result = extract_docx(path)
    elif ext == ".doc":
        result = extract_doc(path)
    elif ext == ".html":
        result = extract_html(path)
    elif ext == ".txt":
        result = extract_txt(path)
    elif ext == ".dcm":
        result = extract_dicom(path)
    elif ext == ".hl7":
        result = extract_hl7(path)
    elif ext == ".xml":
        result = extract_xml(path)
    elif ext == ".json":
        result = extract_fhir_json(path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    result.setdefault("file_type", detected_type)
    result.setdefault("file_extension", ext)
    return result
