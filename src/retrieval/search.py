import re
import difflib

from sentence_transformers import SentenceTransformer
from src.vector_store.qdrant_store import count_chunks, query_chunks
from src.retrieval.document_context import get_active_document


MODEL_NAME = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


# ==========================================================
# RELEVANCE FILTERING
# ==========================================================

def _matches_fuzzy_keyword(query, targets, threshold=0.84, min_length=6):
    """Return True when any word in query closely matches one of targets."""

    query_words = re.findall(r"\b[a-z]+\b", (query or "").lower())

    for word in query_words:
        if len(word) < min_length:
            continue
        for target in targets:
            if difflib.SequenceMatcher(None, word, target).ratio() >= threshold:
                return True

    return False


def _is_off_topic_query(query):
    """Return True when the query is clearly non-medical trivia or programming/AI."""

    if not query:
        return False

    q = query.lower().strip()
    off_topic_patterns = [
        r"\bpython\b",
        r"\bjava\b",
        r"\bjavascript\b",
        r"\btypescript\b",
        r"\bc\+\+\b",
        r"\bprogramming(?:\s+language)?\b",
        r"\balgorithm(?:s)?\b",
        r"\bbinary search\b",
        r"\bdata structure(?:s)?\b",
        r"\breverse a string\b",
        r"\bsorting\b",
        r"\bartificial intelligence\b",
        r"\bmachine learning\b",
        r"\bcapital of\b",
        r"\bcook\b",
        r"\bpasta\b",
        r"\bfifa\b",
        r"\bworld cup\b",
    ]
    return any(re.search(pattern, q) for pattern in off_topic_patterns)


def is_report_related_query(query, active_document=None):
    """
    Return True when a query is reasonably connected
    to uploaded medical reports.

    Medical-content questions are allowed even when no
    active document is selected. When an active document is
    explicitly selected, any non-off-topic question is allowed
    to search within that report.
    """

    if not query or not query.strip():
        return False

    query = query.lower().strip()

    if _is_off_topic_query(query):
        return False

    # Direct references to reports and medical documents
    report_patterns = [
        r"\bmy reports?\b",
        r"\bthis reports?\b",
        r"\bthe report\b",
        r"\buploaded report\b",
        r"\bmedical report\b",
        r"\bmy scan\b",
        r"\bthis scan\b",
        r"\bmy test results?\b",
        r"\bmy prescription\b",
        r"\bthis prescription\b",
        r"\bmy medical records?\b",
        r"\bmy medical condition\b",
        r"\bmy health problems?\b",
        r"\bhealth problems?\b",
        r"\bwhat does my diagnosis mean\b",
    ]

    if any(re.search(pattern, query) for pattern in report_patterns):
        return True

    # Explicit medical document types
    document_patterns = [
        r"\bmri\b",
        r"\bct scan\b",
        r"\bct\b",
        r"\bcomputed tomography\b",
        r"\bx-ray\b",
        r"\bxray\b",
        r"\bradiograph\b",
        r"\bultrasound\b",
        r"\bsonography\b",
        r"\becg\b",
        r"\bekg\b",
        r"\belectrocardiogram\b",
        r"\becho report\b",
        r"\bechocardiogram\b",
        r"\bcbc report\b",
        r"\blab(?:oratory)? report\b",
        r"\bblood report\b",
        r"\bbiopsy report\b",
        r"\bpathology report\b",
        r"\bdischarge summary\b",
        r"\badmission summary\b",
        r"\bprescription\b",
        r"\bdicom\b",
        r"\bhl7\b",
        r"\bfhir\b",
        r"\bcda\b",
    ]

    if any(re.search(pattern, query) for pattern in document_patterns):
        return True

    # Explicit report section references
    section_patterns = [
        r"\bfindings\b",
        r"\bimpression\b",
        r"\bconclusion\b",
        r"\bclinical history\b",
        r"\bclinical information\b",
        r"\brecommendations?\b",
        r"\btechnique section\b",
    ]

    if any(re.search(pattern, query) for pattern in section_patterns):
        return True

    # Medical report content is allowed even without
    # an active document selected.
    medical_content_patterns = [
        r"\bfree fluid\b",
        r"\bfluid\b",
        r"\babdominal cavity\b",
        r"\babdominal organs?\b",
        r"\borgan(s)?\b",
        r"\bscan findings?\b",
        r"\bmedical findings?\b",
        r"\bwhat was found\b",
        r"\bwhat does .* show\b",
        r"\b(?:is|are|was|were)\b.*\b(?:normal|abnormal)\b.*\b(?:report|reports|result|results|test|tests|scan|scans)\b",
        r"\b(?:report|reports|result|results|test|tests|scan|scans)\b.*\b(?:normal|abnormal)\b",
        r"\b(?:reference (?:range|interval|value|values)|biological reference|normal range)\b",
        r"\b(?:parameters?|biomarkers?|analytes?|metrics?|markers?|indices?|indicators?)\b",
        r"\b(?:require(?:s)? attention|needs? attention|out of range|outside (?:the )?(?:normal|reference) range|within (?:the )?(?:normal|reference) range|flagged|borderline)\b",
        r"\b(?:function of|what does .* indicate|what do .* indicate|significance of|role of)\b",
        r"\b(?:is|are|was|were|why is|why are)\b.*\b(?:level|levels|count|counts|value|values|reading|readings|percentage|ratio|rate)\b.*\b(?:normal|abnormal|high|low|elevated|decreased|below|above|within|okay|ok)\b",
        r"\b(?:level|levels|count|counts|value|values|reading|readings)\b.*\b(?:normal|abnormal|high|low|below|above)\b",
        r"\b(?:serum|urea|creatinine|sodium|potassium|calcium|albumin|globulin|phosphorus|uric acid|glucose|blood sugar|blood pressure|heart rate|pulse|ferritin|troponin|electrolytes?|vitamin|kidney function|renal function|liver function|lipid|thyroid|biochemistry|haematology|hematology|urinalysis)\b",
        r"\bany abnormalities?\b",
        r"\bmedicines?\b",
        r"\bmedications?\b",
        r"\bsymptoms?\b",
        r"\badvice\b",
        r"\binstructions\b",
    ]

    if any(
        re.search(pattern, query)
        for pattern in medical_content_patterns
    ):
        return True

    # Any query naming a supported report type or report-specific keyword
    # (e.g., haemoglobin, cbc, blood test, biopsy, echocardiogram) is report-related.
    if detect_document_types(query):
        return True

    # Typo-tolerant fallback for key medical report terms (e.g., "imression",
    # "abnormalties", "medcines", "prescripton").
    if _matches_fuzzy_keyword(
        query,
        [
            "impression",
            "findings",
            "abnormalities",
            "recommendation",
            "prescription",
            "medicines",
            "medications",
            "symptoms",
        ],
    ):
        return True

    # When the user has focused on a specific active document, allow general
    # questions about that document unless blocked above as off-topic or
    # rejected later by explicit missing-attribute / semantic checks.
    if active_document:
        return True

    return False


# ==========================================================
# DOCUMENT TYPE DETECTION
# ==========================================================

DOCUMENT_TYPE_ALIASES = {
    "x-ray report": "X-Ray Report",
    "cbc report": "Laboratory Report",
    "echo report": "Echocardiography Report",
}


def normalize_document_type_name(document_type):
    """Normalize legacy or variant document type names to classifier labels."""

    if not document_type or not isinstance(document_type, str):
        return document_type

    cleaned = document_type.strip()
    return DOCUMENT_TYPE_ALIASES.get(cleaned.lower(), cleaned)


def get_document_type_keywords():
    """Return the keywords used to identify supported report types."""

    return {
        "MRI Report": [
            r"\bmri\b",
            r"\bmagnetic resonance\b"
        ],

        "CT Report": [
            r"\bct scan\b",
            r"\bct\b",
            r"\bcomputed tomography\b"
        ],

        "X-Ray Report": [
            r"\bx-ray\b",
            r"\bxray\b",
            r"\bradiograph\b"
        ],

        "Ultrasound Report": [
            r"\bultrasound\b",
            r"\bsonography\b"
        ],

        "Prescription": [
            r"\bprescription\b",
            r"\bprescribed\b",
            r"\bmedicine\b",
            r"\bmedicines\b",
            r"\bmedication\b",
            r"\bmedications\b",
        ],

        "Laboratory Report": [
            r"\bcbc\b",
            r"\bcomplete blood count\b",
            r"\blab report\b",
            r"\blaboratory report\b",
            r"\bblood report\b",
            r"\bblood test\b",
            r"\bhemoglobin\b",
            r"\bhaemoglobin\b",
            r"\brbc\b",
            r"\bwbc\b",
            r"\bpcv\b",
            r"\bmcv\b",
            r"\bmch\b",
            r"\bmchc\b",
            r"\brdw(?:-cv|-sd)?\b",
            r"\bmpv\b",
            r"\bnrbc\b",
            r"\bplatelet(?:s)?\b",
            r"\bneutrophil(?:s)?\b",
            r"\blymphocyte(?:s)?\b",
            r"\bmonocyte(?:s)?\b",
            r"\beosinophil(?:s)?\b",
            r"\bbasophil(?:s)?\b",
            r"\besr\b",
            r"\bhba1c\b",
            r"\btsh\b",
            r"\bbilirubin\b",
            r"\bcreatinine\b",
            r"\bcholesterol\b",
            r"\btriglycerides?\b",
            r"\bserum\b",
            r"\burea\b",
            r"\buric acid\b",
            r"\bcalcium\b",
            r"\bsodium\b",
            r"\bpotassium\b",
            r"\balbumin\b",
            r"\bphosphorus\b",
            r"\belectrolytes?\b",
            r"\bbiochemistry\b",
            r"\bhaematology\b",
            r"\bhematology\b",
            r"\blipid profile\b",
            r"\bliver function\b",
            r"\bkidney function\b",
            r"\brenal function\b",
            r"\bthyroid\b",
        ],

        "ECG Report": [
            r"\becg\b",
            r"\bekg\b",
            r"\belectrocardiogram\b"
        ],

        "Echocardiography Report": [
            r"\becho\b",
            r"\bechocardiogram\b",
            r"\bechocardiography\b",
        ],

        "Pathology Report": [
            r"\bbiopsy\b",
            r"\bpathology\b",
            r"\bhistopathology\b"
        ],

        "Discharge Summary": [
            r"\bdischarge summary\b",
            r"\bdischarged\b"
        ],

        "Admission Summary": [
            r"\badmission summary\b",
        ],
    }


def is_comparison_query(query):
    """Return True when the query explicitly asks to compare multiple reports."""

    if not query:
        return False

    q = query.lower()
    comparison_patterns = [
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bcomparing\b",
        r"\bversus\b",
        r"\bvs\.?\b",
        r"\bdifference(?:s)? between\b",
        r"\bacross (?:my |the )?reports?\b",
        r"\bboth (?:my |the )?(?:reports?|scans?)\b",
    ]
    return any(re.search(pattern, q) for pattern in comparison_patterns)


def detect_document_types(query):
    """Return every document type explicitly mentioned in the query."""

    if not query:
        return []

    query = query.lower()
    matched_types = []

    for document_type, patterns in get_document_type_keywords().items():
        first_pos = None
        for pattern in patterns:
            match = re.search(pattern, query)
            if match and (first_pos is None or match.start() < first_pos):
                first_pos = match.start()
        if first_pos is not None:
            matched_types.append((first_pos, document_type))

    # Fuzzy fallback for typo'd prescription queries like "medcines"
    if not matched_types and _matches_fuzzy_keyword(
        query, ["prescription", "medicines", "medications"]
    ):
        matched_types.append((0, "Prescription"))

    # Preserve appearance order in the query so the latest target is last.
    matched_types.sort(key=lambda item: item[0])
    detected_types = [doc_type for _, doc_type in matched_types]

    # If the user explicitly switches away from an earlier type (e.g.
    # "instead of the MRI, tell me about my CT report"), target only the new type.
    if len(detected_types) > 1 and not is_comparison_query(query):
        switch_patterns = [
            r"\binstead of\b",
            r"\brather than\b",
            r"\bnot (?:the |my )?(?:mri|ct|prescription)\b",
            r"\bswitch to\b",
            r"\bnow tell me about\b",
        ]
        if any(re.search(pattern, query) for pattern in switch_patterns):
            return [detected_types[-1]]

    return detected_types


def detect_document_type(query):
    """Backward-compatible helper returning the first detected type."""

    detected_types = detect_document_types(query)

    return detected_types[0] if detected_types else None


# ==========================================================
# SECTION INTENT DETECTION
# ==========================================================

def detect_section_intent(query):
    query = query.lower()

    section_patterns = {
        "Additional Findings": [
            r"\badditional findings\b",
            r"\bother findings\b",
            r"\bextra findings\b",
            r"\bother abnormalities\b",
            r"\bany other findings\b",
            r"\bother observations\b"
        ],

        "Impression": [
            r"\bimpression\b",
            r"\bconclusion\b",
            r"\bsummary of findings\b",
            r"\boverall result\b",
            r"\boverall impression\b"
        ],

        "Recommendation": [
            r"\brecommendation\b",
            r"\brecommendations\b",
            r"\brecommended\b",
            r"\badvised\b",
            r"\bfollow[- ]?up\b",
            r"\bwhat should be done next\b",
            r"\bnext steps\b",
            r"\bwhat did the report suggest\b",
            r"\bwhat does the report suggest\b",
            r"\bwhat was suggested\b",
            r"\bwhat did the report advise\b"
        ],

        "Clinical Information": [
            r"\bclinical information\b",
            r"\bclinical history\b",
            r"\bpatient history\b",
            r"\bsymptoms\b",
            r"\bwhy was .* performed\b",
            r"\bwhy did .* undergo\b",
            r"\breason for .* scan\b",
            r"\breason for .* test\b",
            r"\bwhat was the reason\b",
            r"\bwhat brought the patient\b",
            r"\bwhat prompted the scan\b"
        ],

        "Technique": [
            r"\btechnique\b",
            r"\bprocedure\b",
            r"\bhow was the scan performed\b",
            r"\bhow was the test performed\b",
            r"\bhow was .* conducted\b"
        ],

        "Prescription": [
            r"\bprescription\b",
            r"\bprescribed\b",
            r"\bmedicines\b",
            r"\bmedications\b",
            r"\bmedicine\b",
            r"\bdrug\b",
            r"\bwhat medication\b",
            r"\bwhat medicine\b"
        ],

        "Diagnosis": [
            r"\bdiagnosis\b",
            r"\bdiagnosed\b"
        ],

        "Advice": [
            r"\badvice\b",
            r"\binstructions\b"
        ],

        "Findings": [
            r"\bfindings\b",
            r"\bobservations\b",
            r"\bwhat was observed\b",
            r"\bwhat did .* observe\b",
            r"\bwhat did .* see\b",
            r"\bwhat was seen\b",
            r"\bwhat is seen\b",
            r"\bwhat was noticed\b",
            r"\bwhat did .* notice\b",
            r"\babnormalities\b",
            r"\babnormality\b",
            r"\bwhat abnormalities\b",
            r"\bwhat does .* show\b",
            r"\bwhat is shown\b",
            r"\bwhat are the results seen\b"
        ]
    }

    section_priority = [
        "Additional Findings",
        "Impression",
        "Recommendation",
        "Clinical Information",
        "Technique",
        "Advice",
        "Prescription",
        "Diagnosis",
        "Findings"
    ]

    for section in section_priority:
        for pattern in section_patterns[section]:
            if re.search(pattern, query):
                return section

    # ------------------------------------------------------
    # TYPO-TOLERANT SECTION DETECTION
    # ------------------------------------------------------
    # Catch small spelling mistakes in key section names (for example,
    # "imression" or "abnormalties") without applying fuzzy matching
    # to every query word or changing the exact-match rules above.
    fuzzy_section_targets = [
        ("Impression", ["impression", "conclusion"]),
        ("Findings", ["findings", "abnormalities", "observations"]),
        ("Recommendation", ["recommendation", "recommendations"]),
        ("Prescription", ["prescription", "medicines", "medications"]),
        ("Clinical Information", ["symptoms"]),
    ]

    for section_name, targets in fuzzy_section_targets:
        if _matches_fuzzy_keyword(query, targets, threshold=0.84, min_length=6):
            return section_name

    return None


# ==========================================================
# GENERAL QUERY INTENT DETECTION
# ==========================================================

def detect_general_query_intent(query):
    query = query.lower()

    general_query_patterns = {
        "overall_summary": [
            r"\boverall\b",
            r"\bsummarize\b",
            r"\bsummary\b",
            r"\bin short\b",
            r"\bwhole report\b",
            r"\bentire report\b",
            r"\bcomplete report\b",
            r"\bwhat does .* report say\b",
        ],

        "simple_explanation": [
            r"\bsimple words\b",
            r"\bsimple language\b",
            r"\bexplain .* simply\b",
            r"\bexplain .* simple\b",
            r"\bunderstand\b",
            r"\bwhat should i understand\b",
        ],

        "important_points": [
            r"\bimportant points\b",
            r"\bkey points\b",
            r"\bmain points\b",
            r"\bhighlights\b",
            r"\bmost important\b",
        ],

        # Questions asking whether report results are normal or abnormal.
        "normality_check": [
            r"\beverything (?:is )?normal\b",
            r"\ball (?:the )?(?:results|reports|findings) (?:are )?normal\b",
            r"\b(?:are|is) .*\bnormal\b",
            r"\banything abnormal\b",
            r"\bany abnormalities\b",
            r"\bis anything wrong\b",
            r"\bwhat is abnormal\b",
        ],

        # Questions asking which health problems or conditions are described.
        "health_condition": [
            r"\bhealth problems?\b",
            r"\bwhat problems do i have\b",
            r"\bwhat health issues do i have\b",
            r"\bwhat is wrong with me\b",
            r"\bwhat condition do i have\b",
        ],

        "medical_condition": [
            r"\bmedical condition\b",
            r"\bmy condition\b",
            r"\bmy health condition\b",
            r"\btell me about .*condition\b",
        ],

        "seriousness": [
            r"\bserious\b",
            r"\bseriously\b",
            r"\bconcerning\b",
            r"\banything wrong\b",
            r"\bproblem\b",
            r"\bissue\b",
        ],
    }

    for intent, patterns in general_query_patterns.items():
        for pattern in patterns:
            if re.search(pattern, query):
                return intent

    return None


# ==========================================================
# CHUNK SECTION EXTRACTION
# ==========================================================

def get_chunk_section(chunk_text):
    if not chunk_text:
        return None

    match = re.search(
        r"^\s*Section:\s*(.+)",
        chunk_text,
        re.IGNORECASE
    )

    if match:
        return match.group(1).strip()

    return None


# ==========================================================
# SECTION MATCHING
# ==========================================================

def section_matches(expected_section, actual_section):
    """
    Check whether an actual chunk section matches the section
    requested by the user.

    Some documents use different headings for equivalent content.
    """

    if not expected_section or not actual_section:
        return False

    expected = expected_section.strip().lower()
    actual = actual_section.strip().lower()

    if expected == actual:
        return True

    # Impression and Conclusion are treated as equivalent.
    equivalent_sections = {
        "impression": {"impression", "conclusion"},
        "conclusion": {"impression", "conclusion"},
    }

    if actual in equivalent_sections.get(expected, set()):
        return True

    # General Findings can include Additional Findings.
    if expected == "findings":
        return actual in {
            "findings",
            "additional findings",
        }

    # Clinical Information and Clinical Notes describe
    # the patient's history, symptoms, or reason for examination.
    clinical_information_sections = {
        "clinical information",
        "clinical notes",
    }

    if (
        expected in clinical_information_sections
        and actual in clinical_information_sections
    ):
        return True

    return False


# ==========================================================
# GENERAL QUERY SECTION PRIORITIES
# ==========================================================

GENERAL_SECTION_PRIORITIES = {
    "overall_summary": {
        "impression": -0.60,
        "conclusion": -0.60,
        "findings": -0.55,
        "additional findings": -0.45,
        "recommendation": 0.20,
        "clinical information": 0.10,
        "technique": 0.50,
        "general": 0.90,
    },

    "simple_explanation": {
        "impression": -0.60,
        "conclusion": -0.60,
        "findings": -0.55,
        "additional findings": -0.45,
        "recommendation": 0.25,
        "clinical information": 0.10,
        "technique": 0.50,
        "general": 0.90,
    },

    "important_points": {
        "impression": -0.60,
        "conclusion": -0.60,
        "findings": -0.55,
        "additional findings": -0.45,
        "recommendation": 0.15,
        "clinical information": 0.20,
        "technique": 0.50,
        "general": 1.00,
    },

    "seriousness": {
        "impression": -0.70,
        "conclusion": -0.70,
        "findings": -0.55,
        "additional findings": -0.40,
        "recommendation": 0.20,
        "clinical information": 0.20,
        "technique": 0.50,
        "general": 0.90,
    },

    # Prioritize evidence that describes symptoms, findings, and conclusions.
    "health_condition": {
        "findings": -0.65,
        "impression": -0.60,
        "conclusion": -0.60,
        "additional findings": -0.50,
        "clinical notes": -0.45,
        "clinical information": -0.40,
        "diagnosis": -0.30,
        "prescription": 0.25,
        "advice": 0.65,
        "recommendation": 0.45,
        "technique": 0.70,
        "general": 0.80,
    },

    # Normality questions should focus on reported findings and conclusions.
    "normality_check": {
        "impression": -0.70,
        "conclusion": -0.70,
        "findings": -0.65,
        "additional findings": -0.60,
        "clinical notes": 0.20,
        "clinical information": 0.25,
        "diagnosis": 0.10,
        "prescription": 0.45,
        "advice": 0.65,
        "recommendation": 0.45,
        "technique": 0.70,
        "general": 0.80,
    },

    "medical_condition": {
        "findings": -0.60,
        "impression": -0.60,
        "conclusion": -0.60,
        "additional findings": -0.50,
        "clinical notes": -0.45,
        "clinical information": -0.40,
        "diagnosis": -0.30,
        "prescription": 0.25,
        "advice": 0.65,
        "recommendation": 0.45,
        "technique": 0.70,
        "general": 0.80,
    },
}


def get_general_section_penalty(
    general_intent,
    actual_section
):
    if not general_intent or not actual_section:
        return 0.0

    section = actual_section.lower()

    priorities = GENERAL_SECTION_PRIORITIES.get(
        general_intent,
        {}
    )

    return priorities.get(section, 0.35)


# ==========================================================
# METADATA / LOW-INFORMATION CHUNK DETECTION
# ==========================================================

def strip_synthetic_disclaimer(chunk_text):
    """Remove synthetic test-report disclaimer sentences from chunk text."""

    if not chunk_text:
        return ""

    cleaned = re.sub(r"^\s*section:\s*[^\n]+\n?", "", chunk_text.lower()).strip()
    cleaned = re.sub(
        r"(?:note:\s*)?this is a fictional(?: report)?[^.]*\.?",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"(?:created )?for software testing(?: and educational purposes)?(?: only)?\.?",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"the medicines and instructions are placeholders,?\s*not medical[^.]*\.?",
        "",
        cleaned,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def is_low_information_chunk(chunk_text):
    """
    Identify chunks that contain mostly metadata,
    incomplete headings, or non-clinical boilerplate.
    """

    if not chunk_text:
        return True

    text = chunk_text.strip().lower()

    # Very short chunks are often incomplete headings or OCR fragments.
    if len(text) < 40:
        return True

    # Incomplete section headings.
    if re.fullmatch(
        r"section:\s*[a-z ]+\s*",
        text
    ):
        return True

    # Metadata-heavy chunks.
    metadata_patterns = [
        r"\bsample medical report\b",
        r"\bpage\s+\d+\b",
        r"\bpatient\s*:",
        r"\breport type\s*:",
        r"\breport date\s*:",
        r"\bdocument type\s*:",
        r"\bmedical report\b",
    ]

    metadata_matches = sum(
        bool(re.search(pattern, text))
        for pattern in metadata_patterns
    )

    if metadata_matches >= 2 and len(text) < 350 and "|" not in text:
        return True

    # Non-clinical boilerplate in synthetic/test documents.
    # Strip trailing disclaimer text first so chunks that combine real
    # clinical guidance (e.g. Recommendation) with a disclaimer note are
    # preserved, while pure-disclaimer chunks are still filtered out.
    substantive_text = re.sub(
        r"[\s\W_]+", " ", strip_synthetic_disclaimer(text)
    ).strip()

    if len(substantive_text) < 12:
        return True

    boilerplate_patterns = [
        r"\bcreated for software testing\b",
        r"\beducational purposes only\b",
        r"\bplaceholders, not medical\b",
        r"\bfor testing purposes only\b",
        r"\bfictional document\b",
        r"\bnot a real medical report\b",
        r"\bnot intended for clinical use\b",
        r"\bfor demonstration purposes only\b",
    ]

    # Pure disclaimer fragments without clinical content were caught above;
    # only reject remaining chunks if they have very little extra content.
    if (
        "software testing" in text
        or "educational purposes" in text
        or "placeholders" in text
    ) and len(substantive_text) < 25:
        return True

    if any(
        re.search(pattern, text)
        for pattern in boilerplate_patterns
    ) and len(substantive_text) < 25:
        return True

    return False


def get_low_information_penalty(chunk_text):
    if is_low_information_chunk(chunk_text):
        return 0.60

    return 0.0


# ==========================================================
# QUERY-SPECIFIC CONTENT RERANKING
# ==========================================================

def get_query_content_penalty(query, chunk_text):
    """
    Penalize chunks that do not contain the type of
    information explicitly requested by the user.
    """

    query = query.lower()
    text = chunk_text.lower()

    medication_query_patterns = [
        r"\bmedicine\b",
        r"\bmedicines\b",
        r"\bmedication\b",
        r"\bmedications\b",
        r"\bdrug\b",
        r"\bdrugs\b",
        r"\bdosage\b",
    ]

    is_medication_query = any(
        re.search(pattern, query)
        for pattern in medication_query_patterns
    )

    if is_medication_query:
        medication_content_patterns = [
            r"\bmedicine\b",
            r"\bmedication\b",
            r"\btablet\b",
            r"\bcapsule\b",
            r"\bdosage\b",
            r"\bmg\b",
            r"\bml\b",
            r"\bsyrup\b",
            r"\binjection\b",
            r"\bprescribed\b",
        ]

        contains_medication_content = any(
            re.search(pattern, text)
            for pattern in medication_content_patterns
        )

        if not contains_medication_content:
            return 0.75

    return 0.0


# ==========================================================
# EXPLICIT QUERY-ATTRIBUTE RELEVANCE VALIDATION
# ==========================================================

def is_chunk_relevant_to_explicit_query(query, chunk_text):
    """
    Reject chunks that do not contain evidence for a specific
    attribute explicitly requested by the user.

    This is deliberately conservative: queries outside the
    supported attribute groups continue through the existing
    semantic retrieval and reranking pipeline.
    """

    query = (query or "").lower()
    text = strip_synthetic_disclaimer(chunk_text)

    # Software, programming-language, algorithm, and technical-version questions.
    technical_query_patterns = [
        r"\bpython\b",
        r"\bjava\b",
        r"\bjavascript\b",
        r"\btypescript\b",
        r"\bc\+\+\b",
        r"\bprogramming(?:\s+language)?\b",
        r"\balgorithm(?:s)?\b",
        r"\bbinary search\b",
        r"\bdata structure(?:s)?\b",
        r"\breverse a string\b",
        r"\bsorting\b",
        r"\bsoftware\b",
        r"\bfirmware\b",
        r"\boperating system\b",
        r"\bsoftware version\b",
        r"\bapplication version\b",
        r"\bversion of (?:the )?(?:software|application|program|python|system)\b",
    ]

    if any(re.search(pattern, query) for pattern in technical_query_patterns):
        technical_evidence_patterns = [
            r"\bpython\b",
            r"\bjava\b",
            r"\bjavascript\b",
            r"\btypescript\b",
            r"\bc\+\+\b",
            r"\bprogramming language\b",
            r"\balgorithm(?:s)?\b",
            r"\bbinary search\b",
            r"\bdata structure(?:s)?\b",
            r"\bsoftware\b",
            r"\bfirmware\b",
            r"\boperating system\b",
            r"\bversion\b",
        ]

        return any(
            re.search(pattern, text)
            for pattern in technical_evidence_patterns
        )

    # Patient attributes: validate each requested attribute separately.
    patient_attribute_requirements = [
        (
            r"\b(?:blood group|blood type)\b",
            [
                r"\bblood group\b",
                r"\bblood type\b",
                r"\babo\b",
                r"\brh factor\b",
            ],
        ),
        (
            r"\b(?:date of birth|birth date|dob)\b",
            [
                r"\bdate of birth\b",
                r"\bbirth date\b",
                r"\bdob\b",
            ],
        ),
        (
            r"\bheight\b",
            [
                r"\bheight\b",
                r"\bcm\b",
                r"\bcentimet(?:er|re)s?\b",
                r"\bmeters?\b",
            ],
        ),
        (
            r"\bweight\b",
            [
                r"\bweight\b",
                r"\bkg\b",
                r"\bkgs\b",
                r"\bkilograms?\b",
            ],
        ),
        (
            r"\b(?:patient'?s )?age\b",
            [
                r"\bage\b",
                r"\byears? old\b",
            ],
        ),
        (
            r"\b(?:patient'?s )?(?:gender|sex)\b",
            [
                r"\bgender\b",
                r"\bsex\b",
                r"\bmale\b",
                r"\bfemale\b",
            ],
        ),
        (
            r"\b(?:hospital admission|admission date|admitted)\b",
            [
                r"\badmission\b",
                r"\badmitted\b",
                r"\bdischarge summary\b",
            ],
        ),
    ]

    requested_attributes = [
        evidence_patterns
        for query_pattern, evidence_patterns in patient_attribute_requirements
        if re.search(query_pattern, query)
    ]

    if requested_attributes:
        # Every explicitly requested patient attribute must be evidenced.
        return all(
            any(re.search(pattern, text) for pattern in evidence_patterns)
            for evidence_patterns in requested_attributes
        )

    # Medication questions must retrieve medication-related content,
    # not merely patient metadata or unrelated clinical notes.
    medication_query_patterns = [
        r"\bmedicine(?:s)?\b",
        r"\bmedication(?:s)?\b",
        r"\bdrug(?:s)?\b",
        r"\bdosage\b",
    ]

    if any(re.search(pattern, query) for pattern in medication_query_patterns):
        medication_evidence_patterns = [
            r"\bmedicine(?:s)?\b",
            r"\bmedication(?:s)?\b",
            r"\bdrug(?:s)?\b",
            r"\btablet(?:s)?\b",
            r"\bcapsule(?:s)?\b",
            r"\bdosage\b",
            r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml)\b",
            r"\bsyrup\b",
            r"\binjection\b",
            r"\bprescribed\b",
        ]

        return any(
            re.search(pattern, text)
            for pattern in medication_evidence_patterns
        )

    return True


def normalize_chunk_for_deduplication(chunk_text):
    """
    Normalize chunk text so identical content can be detected,
    even when whitespace or capitalization differs.
    """

    if not chunk_text:
        return ""

    normalized = chunk_text.lower().strip()
    normalized = re.sub(r"\s+", " ", normalized)

    return normalized


GENERIC_NON_EVIDENCE_WORDS = {
    "the", "and", "for", "are", "was", "were", "with", "from", "about", "what",
    "why", "how", "who", "when", "where", "which", "does", "did", "can", "could",
    "would", "should", "tell", "explain", "mean", "meaning", "used", "help",
    "detect", "disease", "diseases", "medical", "diagnosis", "report", "reports",
    "document", "documents", "result", "results", "test", "tests", "scan", "scans",
    "finding", "findings", "normal", "abnormal", "high", "low", "below", "above",
    "range", "interval", "level", "levels", "count", "counts", "value", "values",
    "have", "has", "had", "this", "that", "these", "those", "your", "mine",
    "write", "program", "code", "works", "work", "create", "make", "give",
}


def _extract_specific_query_tokens(query):
    """Extract content tokens (>= 3 chars) excluding stopwords and generic meta terms."""

    tokens = re.findall(r"\b[a-z0-9]{3,}\b", (query or "").lower())
    return {t for t in tokens if t not in GENERIC_NON_EVIDENCE_WORDS}


def _chunk_matches_specific_query_tokens(query_tokens, chunk_text):
    """Return True when any specific query token appears as a whole word in chunk_text."""

    if not query_tokens or not chunk_text:
        return False

    lowered = chunk_text.lower()
    return any(re.search(rf"\b{re.escape(token)}\b", lowered) for token in query_tokens)


# ==========================================================
# DOCUMENT SEARCH
# ==========================================================

def search_documents(
    query,
    top_k=3,
    document_type=None,
    document_name=None
):
    if not query or not query.strip():
        return []

    # ------------------------------------------------------
    # ACTIVE DOCUMENT CONTEXT + REPORT RELEVANCE FILTER
    # ------------------------------------------------------

    if document_name is None:
        document_name = get_active_document()

    is_explicitly_report_related = is_report_related_query(query, document_name)
    specific_query_tokens = _extract_specific_query_tokens(query)

    if not is_explicitly_report_related and not specific_query_tokens:
        return []

    # ------------------------------------------------------
    # DETECT DOCUMENT TYPE
    # ------------------------------------------------------

    if document_type is None:
        detected_document_types = detect_document_types(query)

    elif isinstance(document_type, (list, tuple, set)):
        detected_document_types = [
            normalize_document_type_name(dt) for dt in document_type
        ]

    else:
        detected_document_types = [normalize_document_type_name(document_type)]

    # Multiple explicitly mentioned report types indicate a comparison query.
    is_multi_document_type_query = len(detected_document_types) > 1

    # ------------------------------------------------------
    # DETECT EXPLICIT SECTION INTENT
    # ------------------------------------------------------

    section_intent = detect_section_intent(query)

    # ------------------------------------------------------
    # DETECT GENERAL CONVERSATIONAL INTENT
    # ------------------------------------------------------

    general_intent = detect_general_query_intent(query)

    # ------------------------------------------------------
    # GENERATE QUERY EMBEDDING
    # ------------------------------------------------------

    query_embedding = model.encode(query).tolist()

    # ------------------------------------------------------
    # RETRIEVE CANDIDATE CHUNKS FROM QDRANT
    # ------------------------------------------------------

    if is_multi_document_type_query:
        # A wider candidate pool helps both requested report types contribute.
        candidate_count = max(top_k * 10, 30)

    else:
        candidate_count = max(top_k * 8, 25)

    total_items = count_chunks()
    if total_items == 0:
        return []

    raw_results = query_chunks(
        query_embedding=query_embedding,
        limit=min(candidate_count, total_items),
        document_types=detected_document_types,
        document_name=document_name,
    )

    # If an active document was explicitly selected and an auto-detected
    # document type filter excluded all its chunks, retry within that document.
    if (
        not raw_results
        and document_name
        and document_type is None
        and detected_document_types
    ):
        raw_results = query_chunks(
            query_embedding=query_embedding,
            limit=min(candidate_count, total_items),
            document_types=None,
            document_name=document_name,
        )

    # For queries that didn't match static report patterns, only proceed when
    # at least one substantive chunk actually contains a queried term.
    if not is_explicitly_report_related:
        has_content_match = any(
            not is_low_information_chunk(text)
            and _chunk_matches_specific_query_tokens(specific_query_tokens, text)
            for text, _, _ in raw_results
        )
        if not has_content_match:
            return []

    retrieved_chunks = []

    # ======================================================
    # SECTION-AWARE + GENERAL QUERY RERANKING
    # ======================================================

    for text, metadata, distance in raw_results:
        # Exclude metadata-only chunks, incomplete headings, and
        # synthetic-document disclaimers before ranking the results.
        if is_low_information_chunk(text):
            continue

        # Reject chunks that cannot support an explicitly requested
        # attribute (for example, a Python version or blood group).
        if not is_chunk_relevant_to_explicit_query(query, text):
            continue

        actual_section = get_chunk_section(text)

        score = distance

        # ----------------------------------------------
        # EXPLICIT SECTION INTENT
        # ----------------------------------------------

        if section_intent:
            if section_matches(
                section_intent,
                actual_section
            ):
                score -= 2.0

            else:
                score += 0.50

        # ----------------------------------------------
        # GENERAL CONVERSATIONAL INTENT
        # ----------------------------------------------

        elif general_intent:
            section_penalty = get_general_section_penalty(
                general_intent,
                actual_section
            )

            score += section_penalty

        # ----------------------------------------------
        # LOW-INFORMATION PENALTY
        # ----------------------------------------------

        score += get_low_information_penalty(text)

        # ----------------------------------------------
        # QUERY-SPECIFIC CONTENT PENALTY
        # ----------------------------------------------

        score += get_query_content_penalty(query, text)

        # ----------------------------------------------
        # LEXICAL TERM MATCH BOOST
        # ----------------------------------------------
        # Dense embeddings over long tabular chunks (e.g. CBC reports) can
        # dilute specific test names or headings; reward exact token matches.
        if specific_query_tokens:
            lowered_text = text.lower()
            matched_tokens = sum(
                1
                for token in specific_query_tokens
                if re.search(rf"\b{re.escape(token)}\b", lowered_text)
            )
            if matched_tokens:
                score -= min(0.25 * matched_tokens, 0.75)

        # ----------------------------------------------
        # STORE RESULT
        # ----------------------------------------------

        retrieved_chunks.append({
            "text": text,
            "metadata": metadata,
            "distance": distance,
            "retrieval_score": score,
            "section": actual_section,
            "section_intent": section_intent,
            "general_intent": general_intent
        })

    # ------------------------------------------------------
    # SORT BY FINAL RETRIEVAL SCORE
    # ------------------------------------------------------

    retrieved_chunks.sort(
        key=lambda result: result["retrieval_score"]
    )

    # ------------------------------------------------------
    # REMOVE DUPLICATE CHUNKS
    # ------------------------------------------------------

    unique_chunks = []
    seen_chunks = set()

    for result in retrieved_chunks:
        normalized_text = normalize_chunk_for_deduplication(
            result["text"]
        )

        if not normalized_text:
            continue

        if normalized_text in seen_chunks:
            continue

        seen_chunks.add(normalized_text)
        unique_chunks.append(result)

    # ------------------------------------------------------
    # ENSURE MULTI-TYPE COMPARISONS INCLUDE EACH REQUESTED TYPE
    # ------------------------------------------------------

    if is_multi_document_type_query and unique_chunks:
        balanced_chunks = []
        selected_indexes = set()

        # Add the highest-ranked chunk from each requested report type first.
        for requested_type in detected_document_types:
            for index, result in enumerate(unique_chunks):
                result_type = result.get(
                    "metadata", {}
                ).get("document_type")

                if result_type == requested_type:
                    balanced_chunks.append(result)
                    selected_indexes.add(index)
                    break

        # Fill remaining slots using the original relevance ranking.
        for index, result in enumerate(unique_chunks):
            if index in selected_indexes:
                continue

            balanced_chunks.append(result)

            if len(balanced_chunks) >= top_k:
                break

        unique_chunks = balanced_chunks

    # ------------------------------------------------------
    # RETURN TOP UNIQUE RESULTS
    # ------------------------------------------------------

    return unique_chunks[:top_k]