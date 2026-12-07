import json
from pathlib import Path

from src.chunking.chunk_validator import validate_chunks


def main():

    chunks_folder = Path("data/processed/chunks")

    chunk_files = sorted(chunks_folder.glob("*_chunks.json"))

    if not chunk_files:
        print("No chunk files found.")
        return

    total_chunks = 0
    total_errors = 0

    print(f"Found {len(chunk_files)} chunk files.")

    for chunk_file in chunk_files:

        with open(chunk_file, "r", encoding="utf-8") as file:
            chunks = json.load(file)

        errors = validate_chunks(chunks)

        total_chunks += len(chunks)
        total_errors += len(errors)

        print("\n" + "=" * 60)
        print(f"Document: {chunk_file.name}")
        print(f"Chunks: {len(chunks)}")

        if errors:
            print(f"Validation Errors: {len(errors)}")

            for error in errors:
                print(f"  - {error}")

        else:
            print("Status: All chunks are valid!")

    print("\n" + "=" * 60)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 60)
    print(f"Total Chunk Files: {len(chunk_files)}")
    print(f"Total Chunks: {total_chunks}")
    print(f"Total Errors: {total_errors}")

    if total_errors == 0:
        print("\nAll generated chunks passed validation! ✅")
    else:
        print("\nSome chunks need to be fixed. ❌")


if __name__ == "__main__":
    main()