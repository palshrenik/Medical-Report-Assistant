import json
import os
from io import BytesIO
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image, ImageOps

from src.document_processing.text_cleaner import clean_text
from src.document_understanding.document_classifier import classify_document
from src.generation.llm_client import extract_text_from_image_bytes


# Minimum text length before we consider OCR necessary
MIN_TEXT_LENGTH = 20


def _use_gemini_ocr():
    return os.getenv("USE_GEMINI_OCR", "true").strip().lower() != "false"


def ocr_pil_image(
    pil_image,
    page_label="Page 1",
    use_gemini_ocr=None,
    hi_res_pil_image=None,
):
    """
    Run the hybrid OCR pipeline on a PIL Image:
    1. Gemini Vision OCR (when enabled and online) for high accuracy on tables/scans.
    2. Local Tesseract OCR fallback in grayscale.

    Returns (cleaned_text, extraction_method).
    """
    try:
        rgb_image = ImageOps.exif_transpose(pil_image).convert("RGB")
        jpeg_buf = BytesIO()
        rgb_image.save(jpeg_buf, format="JPEG", quality=88)
        vision_bytes = jpeg_buf.getvalue()

        gemini_enabled = (
            _use_gemini_ocr() if use_gemini_ocr is None else bool(use_gemini_ocr)
        )
        if gemini_enabled:
            gemini_text = extract_text_from_image_bytes(
                vision_bytes,
                mime_type="image/jpeg",
            )
            if gemini_text:
                cleaned_gemini = clean_text(gemini_text)
                if cleaned_gemini.strip():
                    print(f"  {page_label}: Extracted text using Gemini Vision OCR.")
                    return cleaned_gemini, "gemini_vision_ocr"

            print(
                f"  {page_label}: "
                "Gemini Vision OCR unavailable or empty. Falling back to local Tesseract OCR..."
            )

        target_for_tesseract = hi_res_pil_image if hi_res_pil_image is not None else pil_image
        gray_image = ImageOps.exif_transpose(target_for_tesseract).convert("L")

        ocr_text = pytesseract.image_to_string(
            gray_image,
            lang="eng",
            config="--psm 6",
        )
        ocr_text = clean_text(ocr_text)

        if ocr_text.strip():
            return ocr_text, "ocr"

        print(f"  {page_label}: OCR returned no text.")
        return "", "ocr_failed"

    except pytesseract.TesseractError as error:
        print(f"  {page_label}: Tesseract OCR failed: {error}")
        return "", "ocr_error"

    except Exception as error:
        print(f"  {page_label}: OCR processing error: {error}")
        return "", "ocr_error"


def extract_page_text(page, use_gemini_ocr=None):
    """
    Extract text from a PDF page.

    1. Uses normal PDF text extraction (PyMuPDF) first.
    2. When extracted text is insufficient, tries Gemini Vision OCR (when online
       and configured) for higher accuracy on tables, skewed scans, and handwriting.
    3. Falls back to local Tesseract OCR when offline or if Gemini OCR returns
       no usable text.
    """

    # Attempt normal PDF text extraction
    text = page.get_text()
    text = clean_text(text)

    extraction_method = "pdf_text"

    # Use OCR when normal extraction is insufficient
    if len(text.strip()) < MIN_TEXT_LENGTH:
        page_label = f"Page {page.number + 1}"
        print(f"  {page_label}: Text extraction insufficient. Using OCR...")

        try:
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
            vision_img = Image.open(BytesIO(pixmap.tobytes("png")))

            hi_pixmap = page.get_pixmap(matrix=pymupdf.Matrix(3, 3), alpha=False)
            hi_img = Image.open(BytesIO(hi_pixmap.tobytes("png")))

            return ocr_pil_image(
                pil_image=vision_img,
                page_label=page_label,
                use_gemini_ocr=use_gemini_ocr,
                hi_res_pil_image=hi_img,
            )
        except Exception as error:
            print(f"  {page_label}: OCR processing error: {error}")
            return "", "ocr_error"

    return text, extraction_method


def extract_pdf(pdf_path):

    pdf_path = Path(pdf_path)

    # Validate file existence
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    # Validate file extension
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            "The provided file is not a PDF."
        )

    extracted_pages = []

    try:

        with pymupdf.open(pdf_path) as document:

            if document.needs_pass:
                raise ValueError(
                    f"The PDF file '{pdf_path.name}' is password-protected and cannot be read."
                )

            for page_number, page in enumerate(document, start=1):

                print(f"Extracting page {page_number}...")

                text, extraction_method = extract_page_text(page)

                extracted_pages.append({
                    "page_number": page_number,
                    "text": text,
                    "extraction_method": extraction_method
                })

    except pymupdf.FileDataError as error:

        raise ValueError(
            f"Unable to read the PDF file: {pdf_path}"
        ) from error

    # Combine all page text
    full_text = "\n".join(
        page["text"]
        for page in extracted_pages
    )

    has_extractable_text = bool(full_text.strip())

    # Classify document
    document_type = classify_document(full_text)

    return {
        "document_name": pdf_path.name,
        "document_type": document_type,
        "file_type": "pdf",
        "file_extension": ".pdf",
        "total_pages": len(extracted_pages),
        "has_extractable_text": has_extractable_text,
        "pages": extracted_pages
    }


if __name__ == "__main__":

    reports_folder = Path("data/raw/reports")

    pdf_files = list(reports_folder.glob("*.pdf"))

    if not pdf_files:

        print("No PDF files found.")

    else:

        for pdf_file in pdf_files:

            print("\n" + "=" * 60)
            print(f"Processing: {pdf_file.name}")
            print("=" * 60)

            result = extract_pdf(pdf_file)

            print(f"\nDocument type: {result['document_type']}")
            print(f"Total pages: {result['total_pages']}")

            for page in result["pages"]:

                print(
                    f"\nPage {page['page_number']} "
                    f"({page['extraction_method']}):"
                )

                print(page["text"][:500])

            output_folder = Path("data/processed")
            output_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            output_path = (
                output_folder /
                f"{pdf_file.stem}.json"
            )

            with open(
                output_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    result,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

            print(f"\nSaved to: {output_path}")
