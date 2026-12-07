from src.vector_store.qdrant_store import get_all_metadatas


# Active document for the current Python process
_active_document = None


def get_available_documents():
    """
    Return all unique document names stored in Qdrant.
    """

    metadatas = get_all_metadatas()

    documents = set()

    for metadata in metadatas:
        if metadata:
            document_name = metadata.get("document_name")

            if document_name:
                documents.add(document_name)

    return sorted(documents)


def select_document(document_name):
    """
    Validate and set the active document.
    """

    global _active_document

    available_documents = get_available_documents()

    if document_name not in available_documents:
        raise ValueError(
            f"Document '{document_name}' not found. "
            f"Available documents: {available_documents}"
        )

    _active_document = document_name

    return _active_document


def get_active_document():
    """
    Return the currently selected document.
    """

    return _active_document


def clear_document_selection():
    """
    Clear the active document selection.
    """

    global _active_document

    _active_document = None

    return _active_document