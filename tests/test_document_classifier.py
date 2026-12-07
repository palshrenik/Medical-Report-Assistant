import unittest

from src.document_understanding.document_classifier import classify_document


class TestDocumentClassifier(unittest.TestCase):

    def test_mri_report(self):

        text = "MRI of the lumbar spine."

        result = classify_document(text)

        self.assertEqual(result, "MRI Report")

    def test_ct_report(self):

        text = "CT scan of the abdomen."

        result = classify_document(text)

        self.assertEqual(result, "CT Report")

    def test_prescription(self):

        text = "SAMPLE MEDICAL PRESCRIPTION"

        result = classify_document(text)

        self.assertEqual(result, "Prescription")

    def test_ecg_report(self):

        text = "Electrocardiogram examination."

        result = classify_document(text)

        self.assertEqual(result, "ECG Report")

    def test_pathology_report(self):

        text = "Histopathology and biopsy examination."

        result = classify_document(text)

        self.assertEqual(result, "Pathology Report")

    def test_unknown_document(self):

        text = "Some unrelated document."

        result = classify_document(text)

        self.assertEqual(result, "Unknown")

    def test_empty_text(self):

        result = classify_document("")

        self.assertEqual(result, "Unknown")


if __name__ == "__main__":

    unittest.main()