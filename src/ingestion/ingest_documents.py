import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.document_processing.pdf_extractor import extract_pdf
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


# --------------------------------------------------
# PROCESS ONE DOCUMENT
# --------------------------------------------------

def ingest_document(pdf_path):

    pdf_path = Path(pdf_path)

    print("\n" + "=" * 60)
    print(f"PROCESSING: {pdf_path.name}")
    print("=" * 60)

    # Step 1: Extract and clean PDF text
    print("\n[1/5] Extracting text...")

    document = extract_pdf(pdf_path)

    print(f"Document type: {document['document_type']}")
    print(f"Pages: {document['total_pages']}")

    if not document["has_extractable_text"]:

        print("No extractable text found.")
        print("This PDF may require OCR.")
        return 0

    # Step 2: Save processed document
    PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

    processed_path = (
        PROCESSED_FOLDER / f"{pdf_path.stem}.json"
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
        CHUNKS_FOLDER / f"{pdf_path.stem}_chunks.json"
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
        EMBEDDINGS_FOLDER / f"{pdf_path.stem}_chunks.json"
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
    delete_document_chunks(pdf_path.name)

    upsert_chunks(chunks)

    print(f"Stored {len(chunks)} chunks.")

    print("\n[5/5] Document ingestion completed.")

    print("\n" + "=" * 60)
    print("DOCUMENT INGESTION SUCCESSFUL")
    print("=" * 60)

    print(f"Document: {pdf_path.name}")
    print(f"Type: {document['document_type']}")
    print(f"Pages: {document['total_pages']}")
    print(f"Chunks: {len(chunks)}")
    print(f"Vector database: Updated")

    return len(chunks)


# --------------------------------------------------
# PROCESS ALL PDF DOCUMENTS
# --------------------------------------------------

def ingest_all_documents():

    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    pdf_files = sorted(
        REPORTS_FOLDER.glob("*.pdf")
    )

    if not pdf_files:

        print("No PDF documents found.")

        return

    print("=" * 60)
    print("MEDICAL DOCUMENT INGESTION PIPELINE")
    print("=" * 60)

    print(f"Found {len(pdf_files)} PDF documents.")

    total_chunks = 0
    successful_documents = 0

    for pdf_path in pdf_files:

        try:

            chunks_processed = ingest_document(
                pdf_path
            )

            if chunks_processed > 0:

                total_chunks += chunks_processed
                successful_documents += 1

        except Exception as error:

            print("\nERROR PROCESSING DOCUMENT")
            print(f"Document: {pdf_path.name}")
            print(f"Error: {error}")

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)

    print(f"Documents found: {len(pdf_files)}")
    print(f"Successfully processed: {successful_documents}")
    print(f"Total chunks stored: {total_chunks}")

    print("\nIngestion pipeline finished.")


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    ingest_all_documents()