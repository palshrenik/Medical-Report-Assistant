from pathlib import Path

from PIL import Image, ImageSequence, UnidentifiedImageError

from src.document_processing.pdf_extractor import ocr_pil_image
from src.document_understanding.document_classifier import classify_document


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif"}


def extract_image(image_path, use_gemini_ocr=None):
    """
    Extract text from JPG, JPEG, PNG, and single/multi-page TIFF medical images
    using the hybrid OCR pipeline (Gemini Vision OCR -> Tesseract OCR fallback).
    """

    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    ext = image_path.suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {ext}")

    file_type = "tiff" if ext in (".tiff", ".tif") else "image"
    extracted_pages = []

    try:
        with Image.open(image_path) as img:
            for page_number, frame in enumerate(ImageSequence.Iterator(img), start=1):
                print(f"Extracting image page {page_number} ({image_path.name})...")
                frame_copy = frame.copy()
                text, method = ocr_pil_image(
                    pil_image=frame_copy,
                    page_label=f"Page {page_number}",
                    use_gemini_ocr=use_gemini_ocr,
                )
                extracted_pages.append({
                    "page_number": page_number,
                    "text": text,
                    "extraction_method": method,
                })
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(
            f"Unable to open or decode image file '{image_path.name}': {error}"
        ) from error

    full_text = "\n".join(page["text"] for page in extracted_pages)
    has_extractable_text = bool(full_text.strip())
    document_type = classify_document(full_text)

    return {
        "document_name": image_path.name,
        "document_type": document_type,
        "file_type": file_type,
        "file_extension": ext,
        "total_pages": len(extracted_pages),
        "has_extractable_text": has_extractable_text,
        "pages": extracted_pages,
    }
