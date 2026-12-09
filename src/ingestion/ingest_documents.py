import hashlib
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.document_processing.extractor import extract_document
from src.document_processing.format_detector import is_supported_extension
from src.chunking.chunk_text import chunk_document
from src.vector_store.qdrant_store import delete_document_chunks, upsert_chunks


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

REPORTS_FOLDER = Path("data/raw/reports")
PROCESSED_FOLDER = Path("data/processed")
CHUNKS_FOLDER = PROCESSED_FOLDER / "chunks"
EMBEDDINGS_FOLDER = PROCESSED_FOLDER / "embeddings"

MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40


# --------------------------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------------------------

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)


def _artifact_stem(doc_name):
    path = Path(doc_name)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return path.stem
    return f"{path.stem}_{ext.lstrip('.') or 'file'}"


# --------------------------------------------------
# PROCESS ONE DOCUMENT
# --------------------------------------------------

def ingest_document(file_path):

    file_path = Path(file_path)
    stem_key = _artifact_stem(file_path.name)

    print("\n" + "=" * 60)
    print(f"PROCESSING: {file_path.name}")
    print("=" * 60)

    # Step 1: Extract and clean document text
    print("\n[1/5] Extracting text...")

    document = extract_document(file_path)
    file_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
    document["document_id"] = file_hash[:16]

    print(f"File format: {document.get('file_type', 'unknown')}")
    print(f"Document type: {document['document_type']}")
    print(f"Pages: {document['total_pages']}")

    if not document["has_extractable_text"]:

        print("No extractable text found.")
        print("This document may be blank or require OCR.")
        return 0

    # Step 2: Save processed document
    PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

    processed_path = (
        PROCESSED_FOLDER / f"{stem_key}.json"
    )

    with open(processed_path, "w", encoding="utf-8") as file:

        json.dump(
            document,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Step 3: Create chunks
    print("\n[2/5] Creating chunks...")

    chunks = chunk_document(
        document,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )

    CHUNKS_FOLDER.mkdir(parents=True, exist_ok=True)

    chunks_path = (
        CHUNKS_FOLDER / f"{stem_key}_chunks.json"
    )

    with open(chunks_path, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Created {len(chunks)} chunks.")

    if not chunks:
        print("No chunks generated.")
        return 0

    # Step 4: Generate embeddings
    print("\n[3/5] Generating embeddings...")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    for chunk, embedding in zip(chunks, embeddings):

        chunk["embedding"] = embedding.tolist()

    EMBEDDINGS_FOLDER.mkdir(parents=True, exist_ok=True)

    embeddings_path = (
        EMBEDDINGS_FOLDER / f"{stem_key}_chunks.json"
    )

    with open(embeddings_path, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Step 5: Store in Qdrant
    print("\n[4/5] Updating vector database...")

    # Remove previous vectors belonging to this document
    delete_document_chunks(file_path.name)

    upsert_chunks(chunks)

    print(f"Stored {len(chunks)} chunks.")

    print("\n[5/5] Document ingestion completed.")

    print("\n" + "=" * 60)
    print("DOCUMENT INGESTION SUCCESSFUL")
    print("=" * 60)

    print(f"Document: {file_path.name}")
    print(f"Format: {document.get('file_type', 'unknown')}")
    print(f"Type: {document['document_type']}")
    print(f"Pages: {document['total_pages']}")
    print(f"Chunks: {len(chunks)}")
    print("Vector database: Updated")

    return len(chunks)


# --------------------------------------------------
# PROCESS ALL SUPPORTED DOCUMENTS
# --------------------------------------------------

def ingest_all_documents():

    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    report_files = sorted(
        (
            f for f in REPORTS_FOLDER.iterdir()
            if f.is_file() and is_supported_extension(f.name)
        ),
        key=lambda p: p.name.lower(),
    )

    if not report_files:

        print("No supported medical documents found.")

        return

    print("=" * 60)
    print("MEDICAL DOCUMENT INGESTION PIPELINE")
    print("=" * 60)

    print(f"Found {len(report_files)} supported documents.")

    total_chunks = 0
    successful_documents = 0

    for doc_path in report_files:

        try:

            chunks_processed = ingest_document(
                doc_path
            )

            if chunks_processed > 0:

                total_chunks += chunks_processed
                successful_documents += 1

        except Exception as error:

            print("\nERROR PROCESSING DOCUMENT")
            print(f"Document: {doc_path.name}")
            print(f"Error: {error}")

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)

    print(f"Documents found: {len(report_files)}")
    print(f"Successfully processed: {successful_documents}")
    print(f"Total chunks stored: {total_chunks}")

    print("\nIngestion pipeline finished.")


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    ingest_all_documents()
