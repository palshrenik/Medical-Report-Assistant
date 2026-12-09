import atexit
import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models


load_dotenv()

COLLECTION_NAME = "medical_reports"
EMBEDDING_DIMENSION = 384  # all-MiniLM-L6-v2 output size
EMBEDDINGS_FOLDER = Path("data/processed/embeddings")
VECTOR_DB_FOLDER = Path("vector_store/qdrant_db")

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")


def _create_client():
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)

    VECTOR_DB_FOLDER.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(VECTOR_DB_FOLDER))


client = _create_client()


def close_client():
    """Close Qdrant client cleanly before interpreter shutdown."""

    try:
        client.close()
    except Exception:
        pass


atexit.register(close_client)


def ensure_collection():
    """Ensure the medical_reports Qdrant collection exists."""

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIMENSION,
                distance=models.Distance.EUCLID,
            ),
        )


ensure_collection()


def make_point_id(document_name, chunk_id):
    """Generate a deterministic UUID string for a document chunk."""

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{document_name}::{chunk_id}",
        )
    )


def build_filter(document_types=None, document_name=None):
    """Build a Qdrant Filter for optional document_type and document_name filters."""

    must_conditions = []

    if document_types:
        types_list = [dt for dt in document_types if dt]
        if len(types_list) == 1:
            must_conditions.append(
                models.FieldCondition(
                    key="document_type",
                    match=models.MatchValue(value=types_list[0]),
                )
            )
        elif len(types_list) > 1:
            must_conditions.append(
                models.FieldCondition(
                    key="document_type",
                    match=models.MatchAny(any=types_list),
                )
            )

    if document_name:
        must_conditions.append(
            models.FieldCondition(
                key="document_name",
                match=models.MatchValue(value=document_name),
            )
        )

    if not must_conditions:
        return None

    return models.Filter(must=must_conditions)


def upsert_chunks(chunks):
    """Upsert embedded chunk dictionaries into the Qdrant collection."""

    if not chunks:
        return

    ensure_collection()

    points = []
    for chunk in chunks:
        doc_name = chunk["document_name"]
        chunk_id = chunk["chunk_id"]
        payload = {
            "text": chunk["text"],
            "document_name": doc_name,
            "document_type": chunk["document_type"],
            "page_number": chunk["page_number"],
            "chunk_id": chunk_id,
        }
        if chunk.get("file_type"):
            payload["file_type"] = chunk["file_type"]
        if chunk.get("file_extension"):
            payload["file_extension"] = chunk["file_extension"]
        if chunk.get("document_id"):
            payload["document_id"] = chunk["document_id"]

        points.append(
            models.PointStruct(
                id=make_point_id(doc_name, chunk_id),
                vector=chunk["embedding"],
                payload=payload,
            )
        )

    client.upsert(collection_name=COLLECTION_NAME, points=points)


def delete_document_chunks(document_name):
    """Delete all Qdrant points belonging to a given document_name."""

    if not client.collection_exists(COLLECTION_NAME):
        return

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_name",
                        match=models.MatchValue(value=document_name),
                    )
                ]
            )
        ),
    )


def clear_collection():
    """Recreate the Qdrant collection to remove all stored vectors."""

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    ensure_collection()


def count_chunks():
    """Return the exact number of stored chunk points in Qdrant."""

    if not client.collection_exists(COLLECTION_NAME):
        return 0
    return client.count(collection_name=COLLECTION_NAME, exact=True).count


def get_all_metadatas():
    """Return payload metadata dictionaries for all points in Qdrant."""

    if not client.collection_exists(COLLECTION_NAME):
        return []

    metadatas = []
    offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for record in records:
            payload = record.payload or {}
            metadatas.append({
                "document_name": payload.get("document_name"),
                "document_type": payload.get("document_type"),
                "file_type": payload.get("file_type"),
                "file_extension": payload.get("file_extension"),
                "document_id": payload.get("document_id"),
                "page_number": payload.get("page_number"),
                "chunk_id": payload.get("chunk_id"),
            })
        if next_offset is None:
            break
        offset = next_offset

    return metadatas


def query_chunks(
    query_embedding,
    limit=10,
    document_types=None,
    document_name=None,
):
    """
    Query Qdrant for nearest chunks and return (text, metadata, squared_l2_distance) tuples.
    """

    if not client.collection_exists(COLLECTION_NAME) or limit <= 0:
        return []

    qdrant_filter = build_filter(
        document_types=document_types,
        document_name=document_name,
    )

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        query_filter=qdrant_filter,
        limit=limit,
        with_payload=True,
    )

    results = []
    for point in response.points:
        payload = point.payload or {}
        text = payload.get("text", "")
        metadata = {
            "document_name": payload.get("document_name"),
            "document_type": payload.get("document_type"),
            "file_type": payload.get("file_type"),
            "file_extension": payload.get("file_extension"),
            "document_id": payload.get("document_id"),
            "page_number": payload.get("page_number"),
            "chunk_id": payload.get("chunk_id"),
        }
        # Qdrant EUCLID returns L2 distance; square it to match calibrated L2^2 scoring.
        distance = float(point.score) ** 2
        results.append((text, metadata, distance))

    return results


def store_embeddings():
    """Rebuild the Qdrant vector database from saved embedding JSON files."""

    embedding_files = sorted(EMBEDDINGS_FOLDER.glob("*_chunks.json"))

    if not embedding_files:
        print("No embedding files found.")
        return

    old_count = count_chunks()
    clear_collection()
    if old_count:
        print(f"Removed {old_count} old chunks.")

    total_stored = 0
    print(f"Found {len(embedding_files)} embedding files.")

    for embedding_file in embedding_files:
        print(f"\nProcessing: {embedding_file.name}")

        with open(embedding_file, "r", encoding="utf-8") as file:
            chunks = json.load(file)

        if chunks:
            upsert_chunks(chunks)

        total_stored += len(chunks)
        print(f"Stored {len(chunks)} chunks.")

    print("\n" + "=" * 50)
    print("QDRANT VECTOR DATABASE REBUILD COMPLETED")
    print("=" * 50)
    print(f"Total chunks stored: {total_stored}")
    print(f"Collection name: {COLLECTION_NAME}")
    print(f"Database location: {QDRANT_URL or VECTOR_DB_FOLDER}")


if __name__ == "__main__":
    store_embeddings()
