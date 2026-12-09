from io import BytesIO
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image

from src.document_processing.text_cleaner import clean_text
from src.document_understanding.document_classifier import classify_document


MODALITY_TO_DOCUMENT_TYPE = {
    "MR": "MRI Report",
    "CT": "CT Report",
    "CR": "X-Ray Report",
    "DX": "X-Ray Report",
    "RG": "X-Ray Report",
    "PX": "X-Ray Report",
    "US": "Ultrasound Report",
    "ECG": "ECG Report",
}


def _safe_str(value):
    if value is None:
        return ""
    text = str(value).strip()
    return text


def _extract_sr_content_lines(sequence, depth=0):
    """Recursively extract DICOM Structured Report (SR) ContentSequence items."""
    lines = []
    if not sequence:
        return lines

    indent = "  " * depth
    for item in sequence:
        concept = ""
        concept_seq = getattr(item, "ConceptNameCodeSequence", None)
        if concept_seq and len(concept_seq) > 0:
            concept = _safe_str(getattr(concept_seq[0], "CodeMeaning", ""))

        val_parts = []
        if getattr(item, "TextValue", None):
            val_parts.append(_safe_str(item.TextValue))
        if getattr(item, "DateTime", None):
            val_parts.append(_safe_str(item.DateTime))
        if getattr(item, "Date", None):
            val_parts.append(_safe_str(item.Date))
        if getattr(item, "PersonName", None):
            val_parts.append(_safe_str(item.PersonName))
        num_seq = getattr(item, "MeasuredValueSequence", None)
        if num_seq and len(num_seq) > 0:
            m_item = num_seq[0]
            num_val = _safe_str(getattr(m_item, "NumericValue", ""))
            unit = ""
            u_seq = getattr(m_item, "MeasurementUnitsCodeSequence", None)
            if u_seq and len(u_seq) > 0:
                unit = _safe_str(getattr(u_seq[0], "CodeValue", "") or getattr(u_seq[0], "CodeMeaning", ""))
            if num_val:
                val_parts.append(f"{num_val} {unit}".strip())
        code_seq = getattr(item, "ConceptCodeSequence", None)
        if code_seq and len(code_seq) > 0:
            c_meaning = _safe_str(getattr(code_seq[0], "CodeMeaning", ""))
            if c_meaning:
                val_parts.append(c_meaning)

        value_str = "; ".join(p for p in val_parts if p)
        if concept and value_str:
            lines.append(f"{indent}{concept}: {value_str}")
        elif concept:
            lines.append(f"{indent}{concept}")
        elif value_str:
            lines.append(f"{indent}{value_str}")

        nested = getattr(item, "ContentSequence", None)
        if nested:
            lines.extend(_extract_sr_content_lines(nested, depth + 1))

    return lines


def extract_dicom(file_path):
    """
    Extract available DICOM study metadata, acquisition parameters, and
    embedded structured report / clinical text from a .dcm file.

    Distinguishes metadata extraction from diagnostic pixel interpretation.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"DICOM file not found: {file_path}")

    try:
        ds = pydicom.dcmread(file_path, force=False)
    except Exception as error:
        raise ValueError(
            f"Unable to read DICOM file '{file_path.name}': {error}"
        ) from error

    modality = _safe_str(getattr(ds, "Modality", "")).upper()

    study_fields = [
        ("Modality", modality),
        ("Study Description", _safe_str(getattr(ds, "StudyDescription", ""))),
        ("Series Description", _safe_str(getattr(ds, "SeriesDescription", ""))),
        ("Body Part Examined", _safe_str(getattr(ds, "BodyPartExamined", ""))),
        ("Study Date", _safe_str(getattr(ds, "StudyDate", ""))),
        ("Study Time", _safe_str(getattr(ds, "StudyTime", ""))),
        ("Accession Number", _safe_str(getattr(ds, "AccessionNumber", ""))),
        ("Institution Name", _safe_str(getattr(ds, "InstitutionName", ""))),
    ]

    patient_fields = [
        ("Patient Name", _safe_str(getattr(ds, "PatientName", ""))),
        ("Patient ID", _safe_str(getattr(ds, "PatientID", ""))),
        ("Patient Birth Date", _safe_str(getattr(ds, "PatientBirthDate", ""))),
        ("Patient Sex", _safe_str(getattr(ds, "PatientSex", ""))),
        ("Patient Age", _safe_str(getattr(ds, "PatientAge", ""))),
        ("Referring Physician", _safe_str(getattr(ds, "ReferringPhysicianName", ""))),
        ("Performing Physician", _safe_str(getattr(ds, "PerformingPhysicianName", ""))),
        ("Admitting Diagnoses", _safe_str(getattr(ds, "AdmittingDiagnosesDescription", ""))),
        ("Requested Procedure", _safe_str(getattr(ds, "RequestedProcedureDescription", ""))),
        ("Clinical Reason", _safe_str(getattr(ds, "ReasonForTheRequestedProcedure", ""))),
    ]

    has_pixel_data = "PixelData" in ds
    acq_fields = [
        ("Manufacturer", _safe_str(getattr(ds, "Manufacturer", ""))),
        ("Scanner Model", _safe_str(getattr(ds, "ManufacturerModelName", ""))),
        ("Protocol Name", _safe_str(getattr(ds, "ProtocolName", ""))),
        ("Rows x Columns", f"{getattr(ds, 'Rows', '')} x {getattr(ds, 'Columns', '')}".strip(" x")),
        ("Number of Frames", _safe_str(getattr(ds, "NumberOfFrames", "1" if has_pixel_data else ""))),
        ("Photometric Interpretation", _safe_str(getattr(ds, "PhotometricInterpretation", ""))),
        ("Slice Thickness (mm)", _safe_str(getattr(ds, "SliceThickness", ""))),
        ("Pixel Spacing", _safe_str(getattr(ds, "PixelSpacing", ""))),
        ("Pixel Data Available", "Yes (image preview supported)" if has_pixel_data else "No"),
        ("Study Instance UID", _safe_str(getattr(ds, "StudyInstanceUID", ""))),
        ("Series Instance UID", _safe_str(getattr(ds, "SeriesInstanceUID", ""))),
    ]

    sections = []

    study_lines = [f"{k}: {v}" for k, v in study_fields if v]
    if study_lines:
        sections.append("Clinical Information:\n" + "\n".join(study_lines))

    patient_lines = [f"{k}: {v}" for k, v in patient_fields if v]
    if patient_lines:
        sections.append("Patient & Procedure Metadata:\n" + "\n".join(patient_lines))

    acq_lines = [f"{k}: {v}" for k, v in acq_fields if v]
    if acq_lines:
        sections.append("Technique:\n" + "\n".join(acq_lines))

    comment_lines = []
    for attr, label in (
        ("StudyComments", "Study Comments"),
        ("ImageComments", "Image Comments"),
        ("SeriesComments", "Series Comments"),
    ):
        val = _safe_str(getattr(ds, attr, ""))
        if val:
            comment_lines.append(f"{label}: {val}")

    sr_lines = _extract_sr_content_lines(getattr(ds, "ContentSequence", None))
    if sr_lines:
        comment_lines.extend(sr_lines)

    if comment_lines:
        sections.append("Findings:\n" + "\n".join(comment_lines))

    sections.append(
        "Clinical Notes:\n"
        "Extracted from DICOM metadata and structured tags. "
        "Automated diagnostic image interpretation of pixel data is not performed; "
        "please consult a radiologist or qualified physician for image interpretation."
    )

    full_text = clean_text("\n\n".join(sections))

    document_type = MODALITY_TO_DOCUMENT_TYPE.get(modality)
    if not document_type:
        classified = classify_document(full_text)
        document_type = classified if classified != "Unknown" else "DICOM Study"

    return {
        "document_name": file_path.name,
        "document_type": document_type,
        "file_type": "dicom",
        "file_extension": ".dcm",
        "total_pages": 1,
        "has_extractable_text": bool(full_text.strip()),
        "has_pixel_data": has_pixel_data,
        "pages": [
            {
                "page_number": 1,
                "text": full_text,
                "extraction_method": "dicom_metadata",
            }
        ],
    }


def render_dicom_preview_png(file_path):
    """
    Render a DICOM file's pixel array as PNG bytes for visual preview in the UI.
    Returns PNG bytes if PixelData is present and decodable, or None otherwise.
    Does NOT perform any diagnostic interpretation.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        return None

    ds = pydicom.dcmread(file_path, force=False)
    if "PixelData" not in ds:
        return None

    arr = ds.pixel_array
    if arr is None or arr.size == 0:
        return None

    # Handle multi-frame or color DICOM arrays gracefully
    if arr.ndim == 4:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[-1] not in (3, 4):
        arr = arr[arr.shape[0] // 2]

    arr_float = arr.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr_float = arr_float * slope + intercept

    # Apply DICOM windowing if available
    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)
    if wc is not None and ww is not None:
        try:
            center = float(wc[0] if isinstance(wc, (list, pydicom.multival.MultiValue)) else wc)
            width = float(ww[0] if isinstance(ww, (list, pydicom.multival.MultiValue)) else ww)
            if width > 0:
                low = center - width / 2.0
                high = center + width / 2.0
                arr_float = np.clip((arr_float - low) / (high - low) * 255.0, 0, 255)
            else:
                wc = None
        except Exception:
            wc = None

    if wc is None or ww is None:
        min_v = float(np.min(arr_float))
        max_v = float(np.max(arr_float))
        if max_v > min_v:
            arr_float = (arr_float - min_v) / (max_v - min_v) * 255.0
        else:
            arr_float = np.zeros_like(arr_float)

    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr_float = 255.0 - arr_float

    uint8_arr = np.clip(arr_float, 0, 255).astype(np.uint8)
    img = Image.fromarray(uint8_arr)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
