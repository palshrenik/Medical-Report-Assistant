import re
import unicodedata


def clean_text(text):

    if not text:
        return ""

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Replace multiple spaces or tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove spaces at the beginning and end of lines
    text = "\n".join(
        line.strip()
        for line in text.splitlines()
    )

    # Remove spaces at the beginning and end of the text
    text = text.strip()

    return text

if __name__ == "__main__":

    sample_text = """
        Patient: Sample Patient


        Findings:

        Mild   degenerative   changes.


        Vitamin D: 25 ng/mL
        Blood Pressure: 120/80 mmHg
    """

    cleaned_text = clean_text(sample_text)

    print("Original Text:")
    print(sample_text)

    print("\nCleaned Text:")
    print(cleaned_text)