def classify_document(text):

    if not text:
        return "Unknown"

    text = text.lower()

    # Imaging reports
    if "mri" in text or "magnetic resonance" in text:
        return "MRI Report"

    if "ct scan" in text or "computed tomography" in text:
        return "CT Report"

    if "x-ray" in text or "radiograph" in text:
        return "X-Ray Report"

    if "ultrasound" in text or "sonography" in text:
        return "Ultrasound Report"

    # Laboratory reports
    if (
        "complete blood count" in text
        or "cbc" in text
        or "laboratory report" in text
        or "lab report" in text
    ):
        return "Laboratory Report"

    # Heart-related reports
    if "electrocardiogram" in text or "ecg" in text or "ekg" in text:
        return "ECG Report"

    if "echocardiogram" in text or "echocardiography" in text:
        return "Echocardiography Report"

    # Prescriptions
    if "prescription" in text or "medication prescribed" in text:
        return "Prescription"

    # Hospital documents
    if "discharge summary" in text:
        return "Discharge Summary"

    if "admission summary" in text:
        return "Admission Summary"

    # Pathology
    if "biopsy" in text or "histopathology" in text:
        return "Pathology Report"

    return "Unknown"