import unittest

from src.document_processing.text_cleaner import clean_text


class TestTextCleaner(unittest.TestCase):

    def test_removes_extra_spaces(self):

        text = "Patient   experiencing    pain."

        result = clean_text(text)

        self.assertEqual(
            result,
            "Patient experiencing pain."
        )

    def test_removes_excessive_blank_lines(self):

        text = "Findings:\n\n\n\nMild changes."

        result = clean_text(text)

        self.assertEqual(
            result,
            "Findings:\n\nMild changes."
        )

    def test_preserves_medical_values(self):

        text = (
            "Blood Pressure: 120/80 mmHg\n"
            "Creatinine: 5.2 mg/dL\n"
            "Vitamin D: 25 ng/mL\n"
            "Temperature: 98.6°F\n"
            "Lesion Size: 3 mm\n"
            "Oxygen: 98%\n"
        )

        result = clean_text(text)

        self.assertIn("120/80 mmHg", result)
        self.assertIn("5.2 mg/dL", result)
        self.assertIn("25 ng/mL", result)
        self.assertIn("98.6°F", result)
        self.assertIn("3 mm", result)
        self.assertIn("98%", result)

    def test_empty_text(self):

        result = clean_text("")

        self.assertEqual(result, "")

    def test_none_input(self):

        result = clean_text(None)

        self.assertEqual(result, "")


if __name__ == "__main__":

    unittest.main()