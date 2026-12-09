import base64
import json
import re
from pathlib import Path

import defusedxml.ElementTree as ET

from src.document_processing.format_detector import (
    FHIR_RESOURCE_TYPES,
    decode_text_bytes,
    detect_xml_subtype,
)
from src.document_processing.office_and_text_extractor import extract_html_text
from src.document_processing.text_cleaner import clean_text
from src.document_understanding.document_classifier import classify_document


# ==========================================================
# HL7 v2 PARSER
# ==========================================================

_HL7_SEGMENT_LABELS = {
    "MSH": "Message Header",
    "PID": "Patient Identification",
    "PV1": "Patient Visit",
    "ORC": "Common Order",
    "OBR": "Observation Request",
    "OBX": "Observation Result",
    "NTE": "Notes and Comments",
    "DG1": "Diagnosis",
    "AL1": "Allergy Information",
    "RXE": "Pharmacy Encoded Order",
    "RXA": "Pharmacy Administration",
    "RXO": "Pharmacy Prescription Order",
    "SPM": "Specimen",
    "NK1": "Next of Kin",
}


def _hl7_unescape(value, esc_char="\\", field_sep="|", comp_sep="^", rep_sep="~", sub_sep="&"):
    if not value:
        return ""
    replacements = {
        f"{esc_char}F{esc_char}": field_sep,
        f"{esc_char}S{esc_char}": comp_sep,
        f"{esc_char}R{esc_char}": rep_sep,
        f"{esc_char}T{esc_char}": sub_sep,
        f"{esc_char}E{esc_char}": esc_char,
        f"{esc_char}.br{esc_char}": "\n",
    }
    for token, rep in replacements.items():
        value = value.replace(token, rep)
    return value


def _format_hl7_coded_element(raw_field, comp_sep="^"):
    if not raw_field:
        return ""
    parts = [p.strip() for p in raw_field.split(comp_sep)]
    code = parts[0] if len(parts) > 0 else ""
    text = parts[1] if len(parts) > 1 else ""
    system = parts[2] if len(parts) > 2 else ""
    if text and code:
        return f"{text} ({code}{', ' + system if system else ''})"
    return text or code or " ".join(p for p in parts if p)


def _format_hl7_name(raw_field, comp_sep="^"):
    if not raw_field:
        return ""
    parts = [p.strip() for p in raw_field.split(comp_sep)]
    family = parts[0] if len(parts) > 0 else ""
    given = parts[1] if len(parts) > 1 else ""
    middle = parts[2] if len(parts) > 2 else ""
    name = " ".join(p for p in (given, middle, family) if p)
    return name or raw_field


def extract_hl7(file_path):
    """Parse an HL7 v2 pipe-delimited message while preserving segment structure."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"HL7 file not found: {file_path}")

    raw_bytes = file_path.read_bytes()
    text = decode_text_bytes(raw_bytes).strip()
    lines = [line.strip() for line in re.split(r"[\r\n]+", text) if line.strip()]

    if not lines or not lines[0].startswith("MSH") or len(lines[0]) < 8:
        raise ValueError("Invalid HL7 v2 message: missing MSH header segment.")

    field_sep = lines[0][3]
    enc_chars = lines[0][4:8]
    comp_sep = enc_chars[0] if len(enc_chars) > 0 else "^"
    rep_sep = enc_chars[1] if len(enc_chars) > 1 else "~"
    esc_char = enc_chars[2] if len(enc_chars) > 2 else "\\"
    sub_sep = enc_chars[3] if len(enc_chars) > 3 else "&"

    def _clean_field(val):
        return _hl7_unescape(val, esc_char, field_sep, comp_sep, rep_sep, sub_sep).strip()

    formatted_sections = []
    for line in lines:
        fields = line.split(field_sep)
        seg_id = fields[0].strip().upper()
        if not seg_id:
            continue

        if seg_id == "MSH":
            # In HL7 MSH, field_sep itself is MSH-1 so fields[1] is encoding chars (MSH-2)
            msh_fields = {
                "Sending Application": _clean_field(fields[2]) if len(fields) > 2 else "",
                "Sending Facility": _clean_field(fields[3]) if len(fields) > 3 else "",
                "Receiving Application": _clean_field(fields[4]) if len(fields) > 4 else "",
                "Message Date/Time": _clean_field(fields[6]) if len(fields) > 6 else "",
                "Message Type": _clean_field(fields[8]) if len(fields) > 8 else "",
                "Control ID": _clean_field(fields[9]) if len(fields) > 9 else "",
                "HL7 Version": _clean_field(fields[11]) if len(fields) > 11 else "",
            }
            details = [f"{k}: {v}" for k, v in msh_fields.items() if v]
            formatted_sections.append("[MSH - Message Header]\n" + "\n".join(details))

        elif seg_id == "PID":
            pid_fields = {
                "Patient ID": _clean_field(fields[3].split(comp_sep)[0]) if len(fields) > 3 else "",
                "Patient Name": _format_hl7_name(_clean_field(fields[5]), comp_sep) if len(fields) > 5 else "",
                "Date of Birth": _clean_field(fields[7]) if len(fields) > 7 else "",
                "Sex": _clean_field(fields[8]) if len(fields) > 8 else "",
            }
            details = [f"{k}: {v}" for k, v in pid_fields.items() if v]
            formatted_sections.append("[PID - Patient Identification]\n" + "\n".join(details))

        elif seg_id == "OBR":
            obr_fields = {
                "Order/Panel": _format_hl7_coded_element(_clean_field(fields[4]), comp_sep) if len(fields) > 4 else "",
                "Observation Date/Time": _clean_field(fields[7]) if len(fields) > 7 else "",
                "Ordering Provider": _format_hl7_name(_clean_field(fields[16]), comp_sep) if len(fields) > 16 else "",
                "Result Status": _clean_field(fields[25]) if len(fields) > 25 else "",
            }
            details = [f"{k}: {v}" for k, v in obr_fields.items() if v]
            formatted_sections.append("[OBR - Observation Request]\n" + "\n".join(details))

        elif seg_id == "OBX":
            set_id = _clean_field(fields[1]) if len(fields) > 1 else ""
            val_type = _clean_field(fields[2]) if len(fields) > 2 else ""
            obs_id = _format_hl7_coded_element(_clean_field(fields[3]), comp_sep) if len(fields) > 3 else ""
            obs_val = _clean_field(fields[5]) if len(fields) > 5 else ""
            if val_type in ("CE", "CWE", "CF") and comp_sep in obs_val:
                obs_val = _format_hl7_coded_element(obs_val, comp_sep)
            units = _format_hl7_coded_element(_clean_field(fields[6]), comp_sep) if len(fields) > 6 else ""
            ref_range = _clean_field(fields[7]) if len(fields) > 7 else ""
            abn_flag = _clean_field(fields[8]) if len(fields) > 8 else ""
            status = _clean_field(fields[11]) if len(fields) > 11 else ""

            row = f"OBX-{set_id or '?'}: {obs_id or 'Observation'} = {obs_val}"
            if units:
                row += f" {units}"
            extras = []
            if ref_range:
                extras.append(f"Ref: {ref_range}")
            if abn_flag:
                extras.append(f"Flag: {abn_flag}")
            if status:
                extras.append(f"Status: {status}")
            if extras:
                row += " | " + " | ".join(extras)
            formatted_sections.append(row)

        elif seg_id == "NTE":
            set_id = _clean_field(fields[1]) if len(fields) > 1 else ""
            comment = _clean_field(fields[3]) if len(fields) > 3 else ""
            if comment:
                formatted_sections.append(f"[NTE-{set_id or '1'} Note]: {comment}")

        elif seg_id == "DG1":
            dg_code = _format_hl7_coded_element(_clean_field(fields[3]), comp_sep) if len(fields) > 3 else ""
            dg_desc = _clean_field(fields[4]) if len(fields) > 4 else ""
            dg_type = _clean_field(fields[6]) if len(fields) > 6 else ""
            formatted_sections.append(
                f"[DG1 Diagnosis]: {' | '.join(p for p in (dg_code, dg_desc, dg_type) if p)}"
            )

        elif seg_id == "AL1":
            al_type = _format_hl7_coded_element(_clean_field(fields[2]), comp_sep) if len(fields) > 2 else ""
            allergen = _format_hl7_coded_element(_clean_field(fields[3]), comp_sep) if len(fields) > 3 else ""
            severity = _format_hl7_coded_element(_clean_field(fields[4]), comp_sep) if len(fields) > 4 else ""
            reaction = _clean_field(fields[5]) if len(fields) > 5 else ""
            formatted_sections.append(
                f"[AL1 Allergy]: {' | '.join(p for p in (allergen, al_type, severity, reaction) if p)}"
            )

        else:
            label = _HL7_SEGMENT_LABELS.get(seg_id, seg_id)
            non_empty = [
                f"{seg_id}-{idx}: {_clean_field(val)}"
                for idx, val in enumerate(fields[1:], start=1)
                if _clean_field(val)
            ]
            if non_empty:
                formatted_sections.append(f"[{seg_id} - {label}]\n" + " | ".join(non_empty))

    cleaned = clean_text("\n\n".join(formatted_sections))
    classified = classify_document(cleaned)
    document_type = classified if classified != "Unknown" else "HL7 Clinical Message"

    return {
        "document_name": file_path.name,
        "document_type": document_type,
        "file_type": "hl7",
        "file_extension": ".hl7",
        "total_pages": 1,
        "has_extractable_text": bool(cleaned.strip()),
        "pages": [
            {
                "page_number": 1,
                "text": cleaned,
                "extraction_method": "hl7_parser",
            }
        ],
    }


# ==========================================================
# FHIR JSON & FHIR XML FORMATTER
# ==========================================================

def _format_codeable_concept(obj):
    if not isinstance(obj, dict):
        return str(obj) if obj is not None else ""
    text = (obj.get("text") or "").strip()
    codings = obj.get("coding") or []
    if isinstance(codings, dict):
        codings = [codings]
    coding_parts = []
    for c in codings:
        if not isinstance(c, dict):
            continue
        disp = (c.get("display") or "").strip()
        code = (c.get("code") or "").strip()
        if disp and code:
            coding_parts.append(f"{disp} ({code})")
        elif disp or code:
            coding_parts.append(disp or code)
    if text and coding_parts:
        return f"{text} [{', '.join(coding_parts)}]"
    return text or ", ".join(coding_parts)


def _format_quantity(q):
    if not isinstance(q, dict):
        return str(q) if q is not None else ""
    val = q.get("value")
    unit = q.get("unit") or q.get("code") or ""
    comp = q.get("comparator") or ""
    if val is None:
        return ""
    return f"{comp}{val} {unit}".strip()


def _format_fhir_value(key, val, depth=0):
    indent = "  " * depth
    if val is None or val == "" or val == [] or val == {}:
        return []

    # Skip noisy technical FHIR fields when narrative/clinical fields exist, or keep clean
    if key == "div" and isinstance(val, str):
        narrative = extract_html_text(val)
        return [f"{indent}Narrative: {narrative}"] if narrative else []

    if key in ("code", "category", "medicationCodeableConcept", "vaccineCode", "clinicalStatus", "verificationStatus"):
        if isinstance(val, dict):
            cc = _format_codeable_concept(val)
            return [f"{indent}{key}: {cc}"] if cc else []
        if isinstance(val, list):
            items = [_format_codeable_concept(v) for v in val if isinstance(v, dict)]
            items = [i for i in items if i]
            return [f"{indent}{key}: {'; '.join(items)}"] if items else []

    if key == "valueQuantity" and isinstance(val, dict):
        q = _format_quantity(val)
        return [f"{indent}Value: {q}"] if q else []

    if key == "valueCodeableConcept" and isinstance(val, dict):
        cc = _format_codeable_concept(val)
        return [f"{indent}Value: {cc}"] if cc else []

    if key == "referenceRange" and isinstance(val, list):
        ranges = []
        for rr in val:
            if not isinstance(rr, dict):
                continue
            if rr.get("text"):
                ranges.append(str(rr["text"]))
            else:
                low = _format_quantity(rr.get("low"))
                high = _format_quantity(rr.get("high"))
                if low or high:
                    ranges.append(f"{low} - {high}".strip(" -"))
        return [f"{indent}Reference Range: {'; '.join(ranges)}"] if ranges else []

    if key == "interpretation" and isinstance(val, list):
        interps = [_format_codeable_concept(v) for v in val if isinstance(v, dict)]
        interps = [i for i in interps if i]
        return [f"{indent}Interpretation: {'; '.join(interps)}"] if interps else []

    if key == "presentedForm" and isinstance(val, list):
        lines = []
        for pf in val:
            if not isinstance(pf, dict):
                continue
            ctype = (pf.get("contentType") or "").lower()
            b64 = pf.get("data")
            if b64 and ("text/plain" in ctype or "text/html" in ctype):
                try:
                    decoded = decode_text_bytes(base64.b64decode(b64))
                    if "html" in ctype:
                        decoded = extract_html_text(decoded)
                    if decoded.strip():
                        lines.append(f"{indent}Attached Report ({ctype}): {decoded.strip()}")
                except Exception:
                    pass
        return lines

    if isinstance(val, dict):
        lines = [f"{indent}{key}:"]
        for sub_k, sub_v in val.items():
            lines.extend(_format_fhir_value(sub_k, sub_v, depth + 1))
        return lines if len(lines) > 1 else []

    if isinstance(val, list):
        lines = []
        for idx, item in enumerate(val, start=1):
            if isinstance(item, dict):
                sub_lines = []
                for sub_k, sub_v in item.items():
                    sub_lines.extend(_format_fhir_value(sub_k, sub_v, depth + 1))
                if sub_lines:
                    lines.append(f"{indent}{key} [{idx}]:")
                    lines.extend(sub_lines)
            elif item is not None and str(item).strip():
                lines.append(f"{indent}{key}: {item}")
        return lines

    return [f"{indent}{key}: {val}"]


def _format_fhir_resource(resource, title_prefix=""):
    if not isinstance(resource, dict):
        return ""
    res_type = resource.get("resourceType", "Resource")
    res_id = resource.get("id", "")
    header = f"[{title_prefix}{res_type}" + (f" (ID: {res_id})" if res_id else "") + "]"

    lines = [header]
    for key, val in resource.items():
        if key in ("resourceType", "id", "meta"):
            continue
        lines.extend(_format_fhir_value(key, val, depth=0))
    return "\n".join(lines)


def _format_fhir_document(data):
    """Format a FHIR Resource or Bundle dict into structured readable text."""
    res_type = data.get("resourceType", "")
    if res_type == "Bundle":
        blocks = []
        if data.get("type"):
            blocks.append(f"FHIR Bundle Type: {data.get('type')}")
        if data.get("timestamp"):
            blocks.append(f"Bundle Timestamp: {data.get('timestamp')}")
        entries = data.get("entry") or []
        for idx, entry in enumerate(entries, start=1):
            if isinstance(entry, dict) and isinstance(entry.get("resource"), dict):
                blocks.append(_format_fhir_resource(entry["resource"], title_prefix=f"Entry {idx} - "))
        return clean_text("\n\n".join(b for b in blocks if b))

    return clean_text(_format_fhir_resource(data))


def extract_fhir_json(file_path):
    """Parse and extract structured clinical data from a FHIR JSON file."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"FHIR JSON file not found: {file_path}")

    text = decode_text_bytes(file_path.read_bytes())
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid FHIR JSON syntax: {error}") from error

    if not isinstance(data, dict) or not isinstance(data.get("resourceType"), str) or not data["resourceType"].strip():
        raise ValueError("Invalid FHIR JSON: missing 'resourceType' field.")

    formatted = _format_fhir_document(data)
    classified = classify_document(formatted)
    res_type = data.get("resourceType")
    document_type = classified if classified != "Unknown" else f"FHIR {res_type}"

    return {
        "document_name": file_path.name,
        "document_type": document_type,
        "file_type": "fhir_json",
        "file_extension": ".json",
        "total_pages": 1,
        "has_extractable_text": bool(formatted.strip()),
        "pages": [
            {
                "page_number": 1,
                "text": formatted,
                "extraction_method": "fhir_json_parser",
            }
        ],
    }


# ==========================================================
# XML, CDA/C-CDA XML, AND FHIR XML PARSER
# ==========================================================

def _strip_ns(tag):
    if tag and tag.startswith("{") and "}" in tag:
        return tag.split("}", 1)[1]
    return tag or ""


def _fhir_xml_element_to_dict(elem):
    """Convert a FHIR XML element tree into a FHIR-JSON-like dict."""
    children = list(elem)
    if not children:
        val = elem.attrib.get("value")
        if val is not None:
            return val
        text = (elem.text or "").strip()
        return text or None

    # Special case: FHIR <div xmlns="http://www.w3.org/1999/xhtml">...</div>
    if _strip_ns(elem.tag) == "div":
        return ET.tostring(elem, encoding="unicode")

    # Check if single wrapper around a resource (e.g. <resource><Observation>...</Observation></resource>)
    result = {}
    if elem.attrib.get("value") is not None:
        result["value"] = elem.attrib["value"]

    for child in children:
        key = _strip_ns(child.tag)
        if key in FHIR_RESOURCE_TYPES and _strip_ns(elem.tag) == "resource":
            child_dict = _fhir_xml_element_to_dict(child)
            if isinstance(child_dict, dict):
                child_dict["resourceType"] = key
            return child_dict

        child_val = _fhir_xml_element_to_dict(child)
        if child_val is None:
            continue
        if key in ("coding", "entry", "component", "referenceRange", "interpretation", "category", "presentedForm", "contained"):
            result.setdefault(key, []).append(child_val)
        elif key in result:
            if not isinstance(result[key], list):
                result[key] = [result[key]]
            result[key].append(child_val)
        else:
            result[key] = child_val

    return result


def _extract_cda_xml(root):
    """Extract clinical sections, tables, and header metadata from HL7 CDA XML."""
    blocks = []

    def _find_first_text(parent, local_name):
        for el in parent.iter():
            if _strip_ns(el.tag) == local_name and el.text and el.text.strip():
                return el.text.strip()
        return ""

    doc_title = _find_first_text(root, "title")
    if doc_title:
        blocks.append(f"Clinical Document Title: {doc_title}")

    # Extract CDA structuredBody sections
    for el in root.iter():
        if _strip_ns(el.tag) == "section":
            sec_title = ""
            sec_lines = []
            for child in el:
                cname = _strip_ns(child.tag)
                if cname == "title" and child.text and child.text.strip():
                    sec_title = child.text.strip()
                elif cname == "text":
                    for sub in child.iter():
                        sname = _strip_ns(sub.tag)
                        if sname == "tr":
                            cells = [
                                re.sub(r"\s+", " ", "".join(c.itertext())).strip()
                                for c in sub
                                if _strip_ns(c.tag) in ("th", "td")
                            ]
                            if any(cells):
                                sec_lines.append(" | ".join(cells))
                        elif sname in ("paragraph", "item", "content") and not any(
                            _strip_ns(p.tag) == "tr" for p in sub.iter()
                        ):
                            txt = re.sub(r"\s+", " ", "".join(sub.itertext())).strip()
                            if txt and txt not in sec_lines:
                                sec_lines.append(txt)
                    if not sec_lines:
                        fallback = re.sub(r"\s+", " ", "".join(child.itertext())).strip()
                        if fallback:
                            sec_lines.append(fallback)
            if sec_title or sec_lines:
                header = f"{sec_title}:" if sec_title else "Section:"
                blocks.append(header + "\n" + "\n".join(sec_lines))

    if len(blocks) <= 1:
        # Fall back to generic XML walk if CDA had non-standard structure
        blocks.extend(_extract_generic_xml_lines(root))

    return clean_text("\n\n".join(blocks))


def _extract_generic_xml_lines(elem, depth=0):
    """Recursively serialize any XML element tree into readable indented structure."""
    lines = []
    indent = "  " * depth
    tag = _strip_ns(elem.tag)
    attrs = " ".join(f"{k}={v}" for k, v in elem.attrib.items() if v)
    text = re.sub(r"\s+", " ", (elem.text or "")).strip()
    children = list(elem)

    if not children:
        if text and attrs:
            lines.append(f"{indent}{tag} ({attrs}): {text}")
        elif text:
            lines.append(f"{indent}{tag}: {text}")
        elif attrs:
            lines.append(f"{indent}{tag} ({attrs})")
    else:
        header = f"{indent}{tag}" + (f" ({attrs})" if attrs else "") + (f": {text}" if text else ":")
        lines.append(header)
        for child in children:
            lines.extend(_extract_generic_xml_lines(child, depth + 1))

    return lines


def extract_xml(file_path):
    """Parse generic medical XML, HL7 CDA XML, or FHIR XML while preserving structure."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"XML file not found: {file_path}")

    xml_text = decode_text_bytes(file_path.read_bytes())
    subtype = detect_xml_subtype(xml_text)

    try:
        root = ET.fromstring(xml_text.strip())
    except Exception as error:
        raise ValueError(f"Invalid or corrupted XML document '{file_path.name}': {error}") from error

    if subtype == "fhir_xml":
        fhir_dict = _fhir_xml_element_to_dict(root)
        if isinstance(fhir_dict, dict):
            fhir_dict["resourceType"] = _strip_ns(root.tag)
            formatted = _format_fhir_document(fhir_dict)
        else:
            formatted = clean_text("\n".join(_extract_generic_xml_lines(root)))
        extraction_method = "fhir_xml_parser"
        fallback_doc_type = f"FHIR {_strip_ns(root.tag)}"
    elif subtype == "cda_xml":
        formatted = _extract_cda_xml(root)
        extraction_method = "cda_xml_parser"
        fallback_doc_type = "Clinical Document (CDA XML)"
    else:
        formatted = clean_text("\n".join(_extract_generic_xml_lines(root)))
        extraction_method = "xml_parser"
        fallback_doc_type = "Structured XML Report"

    classified = classify_document(formatted)
    document_type = classified if classified != "Unknown" else fallback_doc_type

    return {
        "document_name": file_path.name,
        "document_type": document_type,
        "file_type": subtype,
        "file_extension": ".xml",
        "total_pages": 1,
        "has_extractable_text": bool(formatted.strip()),
        "pages": [
            {
                "page_number": 1,
                "text": formatted,
                "extraction_method": extraction_method,
            }
        ],
    }
