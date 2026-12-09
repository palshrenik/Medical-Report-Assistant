import json
import re

from src.retrieval.search import (
    detect_document_types,
    is_comparison_query,
    is_report_related_query,
    search_documents,
)
from src.retrieval.document_context import get_active_document
from src.generation.llm_client import generate_response


# ==========================================================
# CONSTANTS
# ==========================================================

API_FAILURE_MESSAGE = (
    "Sorry, both AI models are currently unavailable. "
    "Please try again later."
)

GENERATION_ERROR_MESSAGE = (
    "I couldn't generate a reliable answer right now. "
    "Please try again later."
)

INVALID_CITATION_MESSAGE = (
    "I couldn't verify the citations in the generated answer. "
    "Please try asking your question again."
)

GROUNDING_ERROR_MESSAGE = (
    "I couldn't verify that the generated statements are supported "
    "by the uploaded reports. Please try asking your question again."
)


# ==========================================================
# DOCUMENT GROUPING
# ==========================================================

def group_chunks_by_document(retrieved_chunks):
    """
    Group retrieved chunks by document name and document type.

    The original order of documents and chunks is preserved.
    """

    document_groups = {}

    for chunk in retrieved_chunks:

        metadata = chunk["metadata"]

        document_name = metadata.get(
            "document_name",
            "Unknown document"
        )

        document_type = metadata.get(
            "document_type",
            "Unknown document type"
        )

        document_key = (
            document_name,
            document_type
        )

        if document_key not in document_groups:
            document_groups[document_key] = []

        document_groups[document_key].append(chunk)

    return document_groups


def get_ordered_grouped_chunks(retrieved_chunks):
    """
    Return chunks in exactly the same order used by document grouping.

    This function is shared by context generation and source generation
    to ensure that citation numbers always match their source metadata.
    """

    document_groups = group_chunks_by_document(retrieved_chunks)

    ordered_chunks = []

    for chunks in document_groups.values():
        ordered_chunks.extend(chunks)

    return ordered_chunks


# ==========================================================
# CONTEXT GENERATION
# ==========================================================

def build_context(retrieved_chunks):

    if not retrieved_chunks:
        return ""

    document_groups = group_chunks_by_document(
        retrieved_chunks
    )

    context_parts = []

    source_number = 1
    document_number = 1

    for document_key, chunks in document_groups.items():

        document_name, document_type = document_key

        document_header = (
            f"\n{'=' * 60}\n"
            f"DOCUMENT GROUP {document_number}\n"
            f"Document: {document_name}\n"
            f"Document Type: {document_type}\n"
            f"{'=' * 60}\n"
        )

        context_parts.append(document_header)

        for chunk in chunks:

            metadata = chunk["metadata"]

            page_number = metadata.get(
                "page_number",
                "Unknown"
            )

            chunk_id = metadata.get(
                "chunk_id",
                "Unknown"
            )

            source = (
                f"[Source {source_number}]\n"
                f"Document: {document_name}\n"
                f"Document Type: {document_type}\n"
                f"Page: {page_number}\n"
                f"Chunk ID: {chunk_id}\n"
                f"Content:\n{chunk['text']}\n"
            )

            context_parts.append(source)

            source_number += 1

        document_number += 1

    return "\n\n".join(context_parts)


# ==========================================================
# PROMPT GENERATION
# ==========================================================

def format_conversation_history(conversation_history, max_turns=4):
    """
    Format recent conversation turns for reference only.
    Conversation history helps resolve follow-up wording; it is not
    medical evidence and must never replace retrieved report content.
    """

    if not conversation_history:
        return ""

    recent_history = conversation_history[-max_turns * 2:]
    history_parts = []

    for turn in recent_history:

        if not isinstance(turn, dict):
            continue

        role = turn.get("role")
        content = turn.get("content")

        if role not in ("user", "assistant"):
            continue

        if not isinstance(content, str) or not content.strip():
            continue

        label = "Previous user question" if role == "user" else "Previous assistant response"
        history_parts.append(f"{label}: {content.strip()}")

    return "\n".join(history_parts)


def has_unresolved_followup_reference(question):
    """Return True when the question relies on prior turn context (e.g. 'that finding')."""

    if not question:
        return False

    q = question.lower().strip()
    followup_reference_patterns = [
        r"\bthat finding\b",
        r"\bthis finding\b",
        r"\bthese findings\b",
        r"\bfirst finding\b",
        r"\bthat result\b",
        r"\bthis result\b",
        r"\bthese results\b",
        r"\bexplain it\b",
        r"\bwhat does it mean\b",
        r"\bwhat does this mean\b",
        r"\bis it serious\b",
        r"\bdoes it mention\b",
    ]
    return any(re.search(pattern, q) for pattern in followup_reference_patterns)


def _is_contextual_followup(question):
    """Return True when the question relies on earlier conversation context."""

    if not question:
        return False

    if has_unresolved_followup_reference(question):
        return True

    q = question.lower().strip()
    referential_patterns = [
        r"\b(?:it|its|this|that|these|those|they|them|their)\b",
        r"\b(?:what about|how about|tell me more|anything else|other details)\b",
        r"\b(?:the first|the second|the previous|the above|earlier)\b",
    ]
    return any(re.search(pattern, q) for pattern in referential_patterns)


def build_retrieval_query(question, conversation_history=None):
    """
    Preserve the active conversation topic anchor for follow-up questions
    without leaking an older report type when the user switches reports or
    asks a standalone unrelated question.

    - If the current question already specifies a report type (e.g. 'CT report')
      or asks for a comparison, use it directly so topic switches stay clean.
    - If the current question is neither report-related nor a contextual
      follow-up (e.g. an off-topic programming/general-knowledge question),
      return it directly so prior medical keywords do not pollute retrieval.
    - Otherwise, anchor to the most recent user turn that named a report type
      (or the latest non-pronoun user turn) so follow-ups stay scoped to the
      current active topic.

    Previous assistant responses are deliberately excluded: they are not
    medical evidence and must not be used as a substitute for report text.
    """

    if detect_document_types(question) or is_comparison_query(question):
        return question

    if not conversation_history:
        return question

    active_document = get_active_document()
    if (
        not _is_contextual_followup(question)
        and not is_report_related_query(question, active_document)
    ):
        return question

    user_questions = [
        turn["content"].strip()
        for turn in conversation_history
        if (
            isinstance(turn, dict)
            and turn.get("role") == "user"
            and isinstance(turn.get("content"), str)
            and turn["content"].strip()
        )
    ]

    if not user_questions:
        return question

    # Prefer the most recent user turn that explicitly targeted a report type
    # so MRI -> CT topic switches stay anchored to CT on later follow-ups.
    for prev_question in reversed(user_questions):
        if detect_document_types(prev_question):
            return f"{prev_question} {question}"

    # Next, prefer the most recent self-contained user question.
    for prev_question in reversed(user_questions):
        if not has_unresolved_followup_reference(prev_question):
            return f"{prev_question} {question}"

    return f"{user_questions[0]} {question}"


def create_prompt(question, context, conversation_history=None):

    conversation_context = format_conversation_history(
        conversation_history
    )

    conversation_section = ""

    if conversation_context:
        conversation_section = f"""
CONVERSATION HISTORY (REFERENCE ONLY — NOT MEDICAL EVIDENCE):
{conversation_context}

Use this history only to understand references in the current question.
Do not treat previous assistant statements as facts or evidence.
Every medical-report claim in your answer must be supported by the
CURRENT MEDICAL REPORT CONTEXT below and cited accordingly.
"""

    prompt = f"""
You are a Medical Report Assistant.

Your purpose is to help users understand information written in their
uploaded medical documents.

STRICT RULES:

1. Use ONLY the information present in the provided medical report context.
2. Never invent medical findings, values, dates, medicines, or diagnoses.
3. If the requested information is not present in the provided context,
   clearly say:

   "I couldn't find this information in the provided report context."

4. Do not claim that information is absent from the entire uploaded report
   when only a limited number of retrieved sections are available.
5. Explain medical terminology in simple, understandable language.
6. Preserve medical values, units, measurements, and dates accurately.
7. Do not diagnose the patient.
8. Do not recommend medications, treatments, or procedures.
9. Do not replace advice from a qualified healthcare professional.
10. Cite every report-based factual statement using the source format:
    [Source 1], [Source 2], etc.
11. Use ONLY source numbers that actually exist in the context.
12. Never invent source numbers or citations.
13. If multiple sources support a statement, cite all relevant sources.
14. Clearly distinguish original report information from general medical terminology explanations (e.g., prefix definitions with "In general medical terms, ..."). Never add outside demographic thresholds (such as "for adult females"), clinical interpretations of what high/low values suggest (such as "under-active thyroid" or "anemia"), or possible diagnoses/conditions not written in the report; compare values only against the exact reference interval printed in the report.
15. Do not assume that a normal finding means the patient is completely healthy.
16. Do not assume that an abnormal finding is necessarily dangerous.

MULTI-DOCUMENT RULES:

17. Documents are separated into DOCUMENT GROUP sections.
18. Treat every document group as an independent medical document.
19. Never assume that different documents belong to the same patient.
20. Never combine findings from different documents as though they belong
    to one patient or one medical examination.
21. When using information from multiple documents, clearly identify
    each document by its document name.
22. Keep every finding associated with its original document.
23. If the user asks about a specific report, prioritize information
    from that report.
24. If the question requires information from multiple reports,
    present the information separately under each document.
25. Do not assume that two reports with similar patient details belong
    to the same person unless the provided context explicitly establishes it.

ADDITIONAL RULES:

26. Avoid unnecessary repetition.
27. Do not provide a diagnosis or treatment plan.
28. Do not invent missing patient details.
29. Do not interpret missing information as a normal finding.
30. If the retrieved context is insufficient, clearly communicate
    that limitation.
31. Never cite instruction numbers or rule numbers as report sources.
32. Only use citations in the exact format [Source N].
33. Do not create citations such as [Rules 15, 16] or [Reference 1].
34. If the user asks WHY a finding or value is abnormal, low, high, or present and the report does not explicitly state a cause or reason, clearly state that the uploaded report records the measurement and reference interval [Source N] without stating the underlying cause; NEVER list possible medical causes, conditions, or risk factors (such as iron deficiency, blood loss, or anemia) that are not written in the report.
35. When the user asks what a test or panel present in the report (such as a Complete Blood Count / CBC) measures or includes, list the parameters shown under that test or panel in the report context [Source N], followed by a brief general-terminology explanation.
36. When the user asks about the function, purpose, meaning, or indication of a test or parameter that appears in the report (e.g., "What is the function of serum urea?" or "What does serum creatinine indicate?"), do NOT reply that the information is missing. First report the parameter's measured value, unit, and biological reference interval from the context [Source N], and then explain in plain general medical terms (clearly framed as general medical terminology under Simple Explanation) what that parameter measures or represents.
37. When the user asks which parameters or values require attention, are abnormal, or are out of range, compare every reported value in the context against its printed reference interval and list any out-of-range values with their exact value, unit, and printed reference interval [Source N] (or state clearly if all reported values fall within their printed reference intervals [Source N]).

RESPONSE FORMAT:

Use the following structure when appropriate:

### Information from the Report

Summarize the relevant findings directly from the report.

When multiple documents are used, separate them using their document names.

### Simple Explanation

Explain the findings in easy-to-understand language.

### Important Note

Include a short disclaimer when appropriate.

If the user asks a simple question, answer directly without unnecessarily
using all headings.

CITATION REQUIREMENTS:

- Every factual statement, bullet point, or value about uploaded reports must have an ASCII citation like [Source 1].
- Use exact ASCII brackets [Source N] (never 【Source N】 or non-breaking spaces).
- Citations must use the exact source numbers provided in the context.
- Do not cite a source that does not support the statement.
- General explanations of medical terminology should be distinguished
  from facts stated in the report.
- Do not reuse a citation from one document to support a finding
  from another document.
- The source numbers follow the order in which the DOCUMENT GROUP sections
  and their chunks appear below.
- Never assume that source numbers follow the original retrieval order.

MEDICAL REPORT CONTEXT:

{context}

{conversation_section}

USER QUESTION:

{question}

ANSWER:
"""

    return prompt


# ==========================================================
# SOURCE INFORMATION
# ==========================================================

def build_sources(retrieved_chunks):

    sources = []

    # IMPORTANT:
    # Use the same grouped order as build_context().
    ordered_chunks = get_ordered_grouped_chunks(
        retrieved_chunks
    )

    for index, chunk in enumerate(ordered_chunks, start=1):

        metadata = chunk["metadata"]

        sources.append({
            "source_number": index,
            "document_name": metadata.get(
                "document_name",
                "Unknown document"
            ),
            "document_type": metadata.get(
                "document_type",
                "Unknown document type"
            ),
            "file_type": metadata.get("file_type"),
            "file_extension": metadata.get("file_extension"),
            "document_id": metadata.get("document_id"),
            "page_number": metadata.get(
                "page_number",
                "Unknown"
            ),
            "chunk_id": metadata.get(
                "chunk_id",
                "Unknown"
            ),
            "text": chunk["text"]
        })

    return sources


# ==========================================================
# CITATION VALIDATION
# ==========================================================

def normalize_citations(answer):
    """
    Normalize common LLM citation bracket variants (e.g. full-width brackets
    like 【Source 1】 or multi-source lists like [Source 1, Source 2]) into
    canonical [Source N] tags so validation and UI pills work consistently.
    """

    if not answer or not isinstance(answer, str):
        return answer

    def _expand_group(match):
        nums = re.findall(r"\d+", match.group(1))
        if not nums:
            return match.group(0)
        return " ".join(f"[Source {n}]" for n in nums)

    return re.sub(
        r"[\[【［]\s*Sources?\s+(\d+(?:\s*(?:,|;|and|&)\s*(?:Sources?\s+)?\d+)*)\s*[\]】］]",
        _expand_group,
        answer,
        flags=re.IGNORECASE,
    )


def _is_not_found_refusal(answer):
    """Return True when answer is a concise explicit statement that info is absent."""

    if not answer or not isinstance(answer, str):
        return False

    normalized = answer.strip().lower()
    not_found_phrases = (
        "i couldn't find this information in the provided report context",
        "not present in the provided",
        "does not contain",
        "do not contain",
        "is not mentioned in the provided",
        "are not mentioned in the provided",
        "couldn't find relevant information",
        "cannot answer this question based on the provided",
    )
    return (
        any(phrase in normalized for phrase in not_found_phrases)
        and len(normalized) < 350
    )


def validate_citations(answer, sources):
    """
    Validate that every source number referenced in the answer
    corresponds to an actual retrieved source.

    This validates citation references, not whether the model's
    factual statements are semantically supported by those sources.
    """

    if not answer or not answer.strip():
        return False

    if not sources:
        return False

    citation_pattern = r"\[Source\s+(\d+)\]"

    citations = re.findall(
        citation_pattern,
        answer,
        re.IGNORECASE
    )

    if not citations:
        return _is_not_found_refusal(answer)

    valid_source_numbers = {
        str(source["source_number"])
        for source in sources
    }

    for citation in citations:

        if citation not in valid_source_numbers:
            return False

    return True


# ==========================================================
# SEMANTIC GROUNDING VERIFICATION
# ==========================================================

def verify_answer_grounding(answer, sources):
    """
    Ask the language model to check whether report-specific claims
    are supported by their cited source text.

    This is a conservative, model-assisted check, not a mathematical
    guarantee of factual correctness.
    """

    if not answer or not answer.strip() or not sources:
        return False

    if _is_not_found_refusal(answer):
        return True

    source_context = []

    for source in sources:

        source_context.append(
            f"[Source {source['source_number']}]\n"
            f"Document: {source['document_name']}\n"
            f"Document Type: {source['document_type']}\n"
            f"Page: {source['page_number']}\n"
            f"Content:\n{source['text']}"
        )

    verification_prompt = f"""
You are a strict evidence verifier for a medical-report question-answering
system. Verify the proposed answer sentence by sentence. Do not answer the
medical question and do not add medical knowledge.

Rules:
1. Every factual statement about an uploaded report must be directly
   supported by at least one cited source.
2. The cited source must support the specific statement.
3. A source from one document must not support a statement about another.
4. General medical knowledge must not be used to invent patient-specific
   findings, diagnoses, causes, or external clinical cutoffs.
5. General definitions and physiological explanations of medical terms or
   tests present in the report (such as explaining what a protein,
   electrolyte, urea, or creatinine is/does, or what a panel measures)
   and direct numerical comparisons against a cited reference interval in
   the source (such as noting 11.7 is below 12.0-15.0, or identifying
   out-of-range parameters) are grounded, provided no unprinted
   patient-specific findings, diagnoses, or external clinical thresholds
   are added.
6. A citation number merely existing does not prove source support.
7. If a claim is only partially supported, mark the answer not grounded.
8. Clear statements that information was not found, as well as standard
   informational/medical safety disclaimers (e.g. noting the summary is
   based on the report or advising consultation with a doctor), are
   allowed and must NOT be marked unsupported.
9. Be conservative. If support is unclear, mark it not grounded.

Return ONLY valid JSON in this exact shape:
{{
  "grounded": true,
  "unsupported_claims": []
}}

If any claim is unsupported, return:
{{
  "grounded": false,
  "unsupported_claims": ["brief description of unsupported claim"]
}}

AVAILABLE SOURCES:
{chr(10).join(source_context)}

ANSWER TO VERIFY:
{answer}
"""

    try:

        verification_response = generate_response(
            verification_prompt
        )

    except Exception:

        return False

    if (
        not isinstance(verification_response, str)
        or not verification_response.strip()
    ):
        return False

    cleaned_response = verification_response.strip()

    if cleaned_response.startswith("```"):

        cleaned_response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            cleaned_response,
            flags=re.IGNORECASE
        ).strip()

    try:

        verification_data = json.loads(cleaned_response)

    except (json.JSONDecodeError, TypeError):

        return False

    if not isinstance(verification_data, dict):
        return False

    grounded = verification_data.get("grounded")

    unsupported_claims = verification_data.get(
        "unsupported_claims"
    )

    if not isinstance(grounded, bool):
        return False

    if not isinstance(unsupported_claims, list):
        return False

    if grounded is False or unsupported_claims:
        print(f"[GROUNDING] Rejected unsupported claims: {unsupported_claims}")
        return False

    return True


# ==========================================================
# STANDARD RESPONSE
# ==========================================================

def create_result(
    answer,
    sources=None,
    active_document=None,
    status="success"
):

    return {
        "answer": answer,
        "sources": sources or [],
        "active_document": active_document,
        "status": status
    }


# ==========================================================
# MAIN RAG PIPELINE
# ==========================================================

def answer_question(question, top_k=4, conversation_history=None):

    # ------------------------------------------------------
    # EMPTY QUESTION HANDLING
    # ------------------------------------------------------

    if not question or not question.strip():

        return create_result(
            answer="Please enter a question.",
            active_document=get_active_document(),
            status="invalid_input"
        )

    # ------------------------------------------------------
    # ACTIVE DOCUMENT
    # ------------------------------------------------------

    active_document = get_active_document()

    # ------------------------------------------------------
    # UNRESOLVED FOLLOW-UP WITHOUT CONTEXT
    # ------------------------------------------------------

    if (
        not conversation_history
        and not active_document
        and not detect_document_types(question)
        and has_unresolved_followup_reference(question)
    ):
        return create_result(
            answer=(
                "I couldn't determine which report or finding you are "
                "referring to because there is no active report or earlier "
                "conversation context. Please specify the report or ask a "
                "complete question."
            ),
            active_document=active_document,
            status="no_information"
        )

    # ------------------------------------------------------
    # RETRIEVE RELEVANT CHUNKS
    # ------------------------------------------------------

    try:

        retrieval_query = build_retrieval_query(
            question=question,
            conversation_history=conversation_history
        )

        retrieved_chunks = search_documents(
            query=retrieval_query,
            top_k=top_k
        )

    except Exception:

        return create_result(
            answer=GENERATION_ERROR_MESSAGE,
            active_document=active_document,
            status="retrieval_error"
        )

    # ------------------------------------------------------
    # NO RETRIEVED INFORMATION
    # ------------------------------------------------------

    if not retrieved_chunks:

        return create_result(
            answer=(
                "I couldn't find relevant information in the "
                "uploaded medical reports."
            ),
            active_document=active_document,
            status="no_information"
        )

    # ------------------------------------------------------
    # BUILD GROUPED CONTEXT AND SOURCES
    # ------------------------------------------------------

    context = build_context(retrieved_chunks)

    sources = build_sources(retrieved_chunks)

    # ------------------------------------------------------
    # CREATE PROMPT
    # ------------------------------------------------------

    prompt = create_prompt(
        question=question,
        context=context,
        conversation_history=conversation_history
    )

    # ------------------------------------------------------
    # GENERATE ANSWER
    # ------------------------------------------------------

    try:

        answer = generate_response(prompt)

    except Exception:

        return create_result(
            answer=GENERATION_ERROR_MESSAGE,
            sources=sources,
            active_document=active_document,
            status="generation_error"
        )

    # ------------------------------------------------------
    # HANDLE EMPTY OR INVALID RESPONSE
    # ------------------------------------------------------

    if not answer or not isinstance(answer, str):

        return create_result(
            answer=GENERATION_ERROR_MESSAGE,
            sources=sources,
            active_document=active_document,
            status="generation_error"
        )

    answer = answer.strip()

    if not answer:

        return create_result(
            answer=GENERATION_ERROR_MESSAGE,
            sources=sources,
            active_document=active_document,
            status="generation_error"
        )

    # ------------------------------------------------------
    # HANDLE API FAILURE
    # ------------------------------------------------------

    if answer == API_FAILURE_MESSAGE:

        return create_result(
            answer=answer,
            sources=sources,
            active_document=active_document,
            status="generation_error"
        )

    answer = normalize_citations(answer)

    # ------------------------------------------------------
    # VALIDATE CITATIONS
    # ------------------------------------------------------

    if not validate_citations(answer, sources):

        return create_result(
            answer=INVALID_CITATION_MESSAGE,
            sources=sources,
            active_document=active_document,
            status="citation_error"
        )

    # ------------------------------------------------------
    # VERIFY THAT CITATIONS SUPPORT THE GENERATED CLAIMS
    # ------------------------------------------------------

    if not verify_answer_grounding(answer, sources):

        return create_result(
            answer=GROUNDING_ERROR_MESSAGE,
            sources=sources,
            active_document=active_document,
            status="grounding_error"
        )

    # ------------------------------------------------------
    # RETURN FINAL RESULT
    # ------------------------------------------------------

    return create_result(
        answer=answer,
        sources=sources,
        active_document=active_document,
        status="success"
    )


# ==========================================================
# CLI EXECUTION
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("MEDICAL REPORT ASSISTANT")
    print("=" * 60)

    active_document = get_active_document()

    if active_document:
        print(f"\nActive document: {active_document}")
    else:
        print("\nSearching across all uploaded reports")

    print("\nCommands: /reset clears conversation, /exit ends the session.")

    conversation_history = []

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ("/exit", "exit", "quit"):
            print("\nSession ended.")
            break

        if question.lower() == "/reset":
            conversation_history.clear()
            print("Conversation history cleared.")
            continue

        if not question:
            print("Please enter a question.")
            continue

        print("\nSearching medical reports...")
        print("Generating answer...\n")

        result = answer_question(
            question=question,
            conversation_history=conversation_history
        )

        print("=" * 60)
        print("ANSWER")
        print("=" * 60)
        print(result["answer"])

        print("\n" + "=" * 60)
        print("STATUS")
        print("=" * 60)
        print(result["status"])

        print("\n" + "=" * 60)
        print("ACTIVE DOCUMENT")
        print("=" * 60)
        print(result["active_document"] or "All uploaded reports")

        print("\n" + "=" * 60)
        print("SOURCES")
        print("=" * 60)

        if result["sources"]:

            for source in result["sources"]:
                print(
                    f"\n[Source {source['source_number']}] "
                    f"{source['document_name']}"
                )
                print(f"Type: {source['document_type']}")
                print(f"Page: {source['page_number']}")
                print(f"Chunk ID: {source['chunk_id']}")

        else:
            print("No sources found.")

        conversation_history.append({
            "role": "user",
            "content": question
        })
        conversation_history.append({
            "role": "assistant",
            "content": result["answer"]
        })
