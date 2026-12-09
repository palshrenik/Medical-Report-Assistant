import json
import re
from io import BytesIO
from pathlib import Path

import defusedxml.ElementTree as ET
import olefile
import pydicom
from PIL import Image, UnidentifiedImageError


SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".tiff": "tiff",
    ".tif": "tiff",
    ".docx": "docx",
    ".doc": "doc",
    ".html": "html",
    ".txt": "txt",
    ".dcm": "dicom",
    ".xml": "xml",
    ".hl7": "hl7",
    ".json": "fhir_json",
}

SUPPORTED_EXTENSIONS_DISPLAY = (
    ".pdf, .jpg, .jpeg, .png, .tiff, .tif, .docx, .doc, "
    ".html, .txt, .dcm, .xml, .hl7, .json (FHIR)"
)

FILE_TYPE_LABELS = {
    "pdf": "PDF",
    "image": "Image",
    "tiff": "TIFF",
    "docx": "Word (DOCX)",
    "doc": "Word (DOC)",
    "html": "HTML",
    "txt": "Text",
    "dicom": "DICOM",
    "xml": "XML",
    "fhir_xml": "FHIR XML",
    "cda_xml": "CDA XML",
    "hl7": "HL7",
    "fhir_json": "FHIR JSON",
}

_BINARY_SIGNATURES = (
    b"%PDF-",
    b"PK\x03\x04",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"II*\x00",
    b"MM\x00*",
    b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
    b"GIF87a",
    b"GIF89a",
)

_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"

FHIR_RESOURCE_TYPES = {
    "Bundle",
    "DiagnosticReport",
    "Observation",
    "Patient",
    "Condition",
    "MedicationRequest",
    "MedicationStatement",
    "MedicationDispense",
    "MedicationAdministration",
    "AllergyIntolerance",
    "Immunization",
    "Procedure",
    "Encounter",
    "DocumentReference",
    "Composition",
    "ImagingStudy",
    "ServiceRequest",
    "Specimen",
    "Practitioner",
    "Organization",
    "CarePlan",
    "Goal",
    "Claim",
    "ExplanationOfBenefit",
}


def is_supported_extension(filename_or_path):
    """Return True when the file has a supported medical document extension."""
    ext = Path(str(filename_or_path or "")).suffix.lower()
    return ext in SUPPORTED_EXTENSIONS


def get_base_file_type(filename_or_path):
    """Return the canonical base file_type for an extension, or None if unsupported."""
    ext = Path(str(filename_or_path or "")).suffix.lower()
    return SUPPORTED_EXTENSIONS.get(ext)


def decode_text_bytes(raw_bytes):
    """
    Decode text bytes safely using UTF-8 (with BOM handling) first,
    then Windows-1252 / Latin-1 fallback.
    """
    if not raw_bytes:
        return ""

    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    return raw_bytes.decode("latin-1", errors="replace")


def _looks_binary(raw_bytes):
    """Return True if raw_bytes contains null bytes or known binary file headers."""
    if not raw_bytes:
        return False
    head = raw_bytes.lstrip()
    if any(head.startswith(sig) for sig in _BINARY_SIGNATURES):
        return True
    # Allow UTF-16 BOM text, reject raw null bytes otherwise
    if not raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) and b"\x00" in raw_bytes[:8192]:
        return True
    return False


def _validate_ole2_word_bytes(raw_bytes, ext):
    """Inspect an OLE2 compound document to detect encryption or invalid Word streams."""
    try:
        with olefile.OleFileIO(BytesIO(raw_bytes)) as ole:
            if ole.exists("EncryptedPackage") or ole.exists("EncryptionInfo"):
                raise ValueError(
                    f"This {ext} file is password-protected or encrypted and cannot be read."
                )
            if ext == ".docx":
                raise ValueError(
                    "Invalid .docx file: expected an Office Open XML archive, not an encrypted or legacy binary file."
                )
            if not ole.exists("WordDocument"):
                raise ValueError(
                    "Invalid .doc file: missing WordDocument stream (file may be corrupted or not a Word document)."
                )
            word_stream = ole.openstream("WordDocument").read(64)
            if len(word_stream) < 34:
                raise ValueError(
                    "Invalid .doc file: WordDocument header is corrupted or incomplete."
                )
            flags = int.from_bytes(word_stream[10:12], "little")
            if flags & 0x0100:
                raise ValueError(
                    "This .doc file is password-protected or encrypted and cannot be read."
                )
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Corrupted or unreadable {ext} file: {error}") from error


def detect_xml_subtype(xml_text):
    """Detect whether an XML string is FHIR XML, HL7 CDA XML, or generic XML."""
    try:
        root = ET.fromstring(xml_text.strip())
    except Exception as error:
        raise ValueError(f"Invalid or corrupted XML document: {error}") from error

    tag = root.tag or ""
    namespace = ""
    local_name = tag
    if tag.startswith("{") and "}" in tag:
        namespace, local_name = tag[1:].split("}", 1)

    if "hl7.org/fhir" in namespace.lower() or local_name in FHIR_RESOURCE_TYPES:
        return "fhir_xml"
    if local_name == "ClinicalDocument" or "urn:hl7-org:v3" in namespace.lower():
        return "cda_xml"
    return "xml"


def validate_file_content(filename, raw_bytes):
    """
    Validate file extension, magic bytes, encryption state, and basic structure.
    Returns the detected canonical file_type string (e.g. 'pdf', 'fhir_json', 'fhir_xml').
    Raises ValueError with a clear user-facing explanation on failure.
    """
    ext = Path(filename).suffix.lower()
    base_type = SUPPORTED_EXTENSIONS.get(ext)
    if not base_type:
        raise ValueError(
            f"Unsupported file format '{ext or 'unknown'}'. "
            f"Supported formats: {SUPPORTED_EXTENSIONS_DISPLAY}."
        )

    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    if ext == ".pdf":
        if not raw_bytes.lstrip().startswith(b"%PDF-"):
            raise ValueError(
                "Invalid PDF file signature. Please upload a valid PDF document."
            )
        return "pdf"

    if ext in (".jpg", ".jpeg", ".png", ".tiff", ".tif"):
        if ext in (".jpg", ".jpeg") and not raw_bytes.startswith(b"\xff\xd8\xff"):
            raise ValueError("Invalid JPEG image signature. File may be corrupted or renamed.")
        if ext == ".png" and not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid PNG image signature. File may be corrupted or renamed.")
        if ext in (".tiff", ".tif") and not raw_bytes.startswith(
            (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
        ):
            raise ValueError("Invalid TIFF image signature. File may be corrupted or renamed.")
        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, Exception) as error:
            raise ValueError(f"Corrupted or unreadable image file: {error}") from error
        return base_type

    if ext == ".docx":
        if raw_bytes.startswith(_OLE2_MAGIC):
            _validate_ole2_word_bytes(raw_bytes, ".docx")
        if not raw_bytes.startswith(_ZIP_MAGIC):
            raise ValueError(
                "Invalid .docx file signature. Please upload a valid Word (.docx) document."
            )
        return "docx"

    if ext == ".doc":
        head = raw_bytes.lstrip()
        if raw_bytes.startswith(_OLE2_MAGIC):
            _validate_ole2_word_bytes(raw_bytes, ".doc")
            return "doc"
        if head.startswith(b"{\\rtf"):
            return "doc"
        if head[:256].lower().startswith((b"<!doctype html", b"<html", b"<?xml")):
            return "doc"
        if raw_bytes.startswith(_ZIP_MAGIC):
            return "doc"
        raise ValueError(
            "Invalid .doc file signature. File appears corrupted or is not a valid Word document."
        )

    if ext == ".dcm":
        try:
            pydicom.dcmread(BytesIO(raw_bytes), stop_before_pixels=True, force=False)
        except Exception as error:
            raise ValueError(
                f"Invalid or corrupted DICOM (.dcm) file: {error}"
            ) from error
        return "dicom"

    if ext == ".txt":
        if _looks_binary(raw_bytes):
            raise ValueError(
                "The uploaded .txt file appears to contain binary data rather than plain text."
            )
        text = decode_text_bytes(raw_bytes)
        if not text.strip():
            raise ValueError("The uploaded .txt file is empty.")
        return "txt"

    if ext == ".html":
        if _looks_binary(raw_bytes):
            raise ValueError(
                "The uploaded .html file appears to contain binary data rather than HTML."
            )
        text = decode_text_bytes(raw_bytes)
        if not text.strip():
            raise ValueError("The uploaded .html file is empty.")
        return "html"

    if ext == ".xml":
        if _looks_binary(raw_bytes):
            raise ValueError(
                "The uploaded .xml file appears to contain binary data rather than XML."
            )
        text = decode_text_bytes(raw_bytes)
        if not text.strip():
            raise ValueError("The uploaded .xml file is empty.")
        return detect_xml_subtype(text)

    if ext == ".hl7":
        if _looks_binary(raw_bytes):
            raise ValueError(
                "The uploaded .hl7 file appears to contain binary data rather than HL7 text."
            )
        text = decode_text_bytes(raw_bytes).strip()
        if not text:
            raise ValueError("The uploaded .hl7 file is empty.")
        lines = [line.strip() for line in re.split(r"[\r\n]+", text) if line.strip()]
        if not lines or not lines[0].startswith("MSH") or len(lines[0]) < 8:
            raise ValueError(
                "Invalid HL7 v2 document: expected an MSH header segment (e.g., 'MSH|^~\\&|...')."
            )
        return "hl7"

    if ext == ".json":
        if _looks_binary(raw_bytes):
            raise ValueError(
                "The uploaded .json file appears to contain binary data rather than JSON."
            )
        text = decode_text_bytes(raw_bytes)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON syntax: {error}") from error

        if not isinstance(parsed, dict) or not isinstance(parsed.get("resourceType"), str) or not parsed["resourceType"].strip():
            raise ValueError(
                "Invalid FHIR JSON document: missing a valid 'resourceType' field "
                "(e.g., 'DiagnosticReport', 'Observation', 'Bundle', or 'Patient')."
            )
        return "fhir_json"

    return base_type
