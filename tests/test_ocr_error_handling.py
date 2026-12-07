from unittest.mock import patch

import pymupdf

from src.document_processing.pdf_extractor import extract_page_text


def create_blank_page():
    document = pymupdf.open()
    page = document.new_page()
    return document, page


def test_gemini_vision_ocr_online_success():

    document, page = create_blank_page()

    with (
        patch(
            "src.document_processing.pdf_extractor.extract_text_from_image_bytes",
            return_value="Findings:   Normal   chest radiograph."
        ),
        patch(
            "src.document_processing.pdf_extractor.pytesseract.image_to_string",
            side_effect=AssertionError("Tesseract should not run when Gemini Vision succeeds")
        ),
    ):

        text, method = extract_page_text(page)

        assert text == "Findings: Normal chest radiograph."
        assert method == "gemini_vision_ocr"

        print("PASS: Online Gemini Vision OCR succeeded without falling back")

    document.close()


def test_gemini_vision_offline_falls_back_to_tesseract():

    document, page = create_blank_page()

    with (
        patch(
            "src.document_processing.pdf_extractor.extract_text_from_image_bytes",
            return_value=None
        ),
        patch(
            "src.document_processing.pdf_extractor.pytesseract.image_to_string",
            return_value="Impression: Normal local OCR study."
        ),
    ):

        text, method = extract_page_text(page)

        assert text == "Impression: Normal local OCR study."
        assert method == "ocr"

        print("PASS: Offline/unavailable Gemini Vision fell back to local Tesseract OCR")

    document.close()


def test_ocr_returns_empty_text():

    document, page = create_blank_page()

    with (
        patch(
            "src.document_processing.pdf_extractor.extract_text_from_image_bytes",
            return_value=None
        ),
        patch(
            "src.document_processing.pdf_extractor.pytesseract.image_to_string",
            return_value=""
        ),
    ):

        text, method = extract_page_text(page)

        assert text == ""
        assert method == "ocr_failed"

        print("PASS: Empty OCR result handled")

    document.close()


def test_tesseract_error():

    document, page = create_blank_page()

    with (
        patch(
            "src.document_processing.pdf_extractor.extract_text_from_image_bytes",
            return_value=None
        ),
        patch(
            "src.document_processing.pdf_extractor.pytesseract.image_to_string",
            side_effect=Exception("Simulated OCR failure")
        ),
    ):

        text, method = extract_page_text(page)

        assert text == ""
        assert method == "ocr_error"

        print("PASS: OCR exception handled")

    document.close()


def run_tests():

    print("=" * 50)
    print("OCR ERROR HANDLING & HYBRID FALLBACK TESTS")
    print("=" * 50)

    tests = [
        test_gemini_vision_ocr_online_success,
        test_gemini_vision_offline_falls_back_to_tesseract,
        test_ocr_returns_empty_text,
        test_tesseract_error
    ]

    passed = 0

    for test in tests:

        try:
            test()
            passed += 1

        except Exception as error:

            print(f"FAIL: {test.__name__}")
            print(error)

    print("\n" + "=" * 50)
    print(f"Tests passed: {passed}/{len(tests)}")
    print("=" * 50)


if __name__ == "__main__":
    run_tests()
