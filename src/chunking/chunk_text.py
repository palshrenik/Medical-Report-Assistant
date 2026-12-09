
import re
from pathlib import Path


SECTION_PATTERNS = [
    "Clinical Information",
    "Clinical History",
    "Clinical Notes",
    "History",
    "Technique",
    "Findings",
    "Additional Findings",
    "Impression",
    "Conclusion",
    "Recommendations",
    "Recommendation",
    "Diagnosis",
    "Opinion",
    "Assessment",
    "Plan",
    "Prescription",
    "Medications",
    "Advice",
]


def chunk_text(text, chunk_size=200, overlap=40):
    """
    Split medical report text into section-aware chunks.

    First attempts to identify medical report sections.
    If sections are not detected, falls back to normal
    word-based chunking.
    """

    if not text:
        return []

    # Validate chunking parameters
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = text.strip()

    # Build regex for detecting section headings
    section_regex = re.compile(
        r"(?i)\b("
        + "|".join(
            re.escape(section)
            for section in sorted(
                SECTION_PATTERNS,
                key=len,
                reverse=True
            )
        )
        + r")\b\s*:?\s*"
    )

    matches = list(section_regex.finditer(text))

    # If no section headings found, use normal chunking
    if not matches:
        return _word_chunk(text, chunk_size, overlap)

    sections = []

    # Text before the first detected section
    if matches[0].start() > 0:

        pre_section_text = text[:matches[0].start()].strip()

        if pre_section_text:
            sections.append({
                "section": "General",
                "text": pre_section_text
            })

    # Extract individual sections
    for index, match in enumerate(matches):

        section_name = match.group(1).strip()

        section_start = match.end()

        if index + 1 < len(matches):
            section_end = matches[index + 1].start()
        else:
            section_end = len(text)

        section_text = text[section_start:section_end].strip()

        if section_text:

            sections.append({
                "section": section_name,
                "text": section_text
            })

    chunks = []

    # Split each section separately
    for section in sections:

        section_chunks = _word_chunk(
            section["text"],
            chunk_size,
            overlap
        )

        for chunk in section_chunks:

            chunks.append(
                f"Section: {section['section']}\n{chunk}"
            )

    return chunks


def _word_chunk(text, chunk_size, overlap):
    """
    Standard word-based chunking fallback.
    """

    if not text:
        return []

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk_words = words[start:end]

        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def chunk_document(
    document,
    chunk_size=200,
    overlap=40
):
    """
    Convert extracted document pages into chunks.

    Each chunk retains document metadata.
    """

    chunks = []

    document_name = document.get("document_name", "unknown")
    document_type = document.get("document_type", "Unknown")
    file_extension = document.get("file_extension") or Path(document_name).suffix.lower()
    file_type = document.get("file_type") or file_extension.lstrip(".") or "unknown"
    document_id = document.get("document_id")

    chunk_counter = 0

    for page in document.get("pages", []):

        page_number = page.get("page_number", 1)

        page_text = page.get("text", "")

        page_chunks = chunk_text(
            page_text,
            chunk_size,
            overlap
        )

        for chunk in page_chunks:

            chunk_record = {
                "chunk_id": chunk_counter,
                "document_name": document_name,
                "document_type": document_type,
                "file_type": file_type,
                "file_extension": file_extension,
                "page_number": page_number,
                "text": chunk
            }
            if document_id:
                chunk_record["document_id"] = document_id

            chunks.append(chunk_record)

            chunk_counter += 1

    return chunks
