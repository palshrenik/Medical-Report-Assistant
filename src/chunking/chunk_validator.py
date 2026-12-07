def validate_chunks(chunks):

    errors = []

    required_fields = [
        "chunk_id",
        "document_name",
        "document_type",
        "page_number",
        "text"
    ]

    seen_chunk_ids = set()

    for index, chunk in enumerate(chunks, start=1):

        # Check required fields
        for field in required_fields:

            if field not in chunk:

                errors.append(
                    f"Chunk {index}: Missing field '{field}'"
                )

        # Check chunk ID
        chunk_id = chunk.get("chunk_id")

        # ID 0 is valid, so only None or missing is invalid
        if chunk_id is None:

            errors.append(
                f"Chunk {index}: Empty chunk ID"
            )

        elif chunk_id in seen_chunk_ids:

            errors.append(
                f"Chunk {index}: Duplicate chunk ID '{chunk_id}'"
            )

        else:

            seen_chunk_ids.add(chunk_id)

        # Check document name
        document_name = chunk.get("document_name")

        if not isinstance(document_name, str) or not document_name.strip():

            errors.append(
                f"Chunk {index}: Empty document name"
            )

        # Check document type
        document_type = chunk.get("document_type")

        if not isinstance(document_type, str) or not document_type.strip():

            errors.append(
                f"Chunk {index}: Empty document type"
            )

        # Check page number
        page_number = chunk.get("page_number")

        if not isinstance(page_number, int) or page_number <= 0:

            errors.append(
                f"Chunk {index}: Invalid page number"
            )

        # Check text
        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():

            errors.append(
                f"Chunk {index}: Empty or invalid text"
            )

    return errors