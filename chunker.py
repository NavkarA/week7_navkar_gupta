"""
chunker.py
----------
Stage 2 of the RAG pipeline: Text Chunking.

Splits raw document text into smaller, overlapping chunks. Chunking
improves retrieval accuracy because embedding a whole document loses
fine-grained detail, while chunks that are too small lose context.

Strategy used here: word-based sliding window with overlap.
(Listed in "Improvements" section: you could swap this for
sentence-aware or recursive character splitting.)
"""

from typing import List, Dict


def chunk_text(
    text: str,
    chunk_size: int = 200,
    chunk_overlap: int = 40,
) -> List[str]:
    """
    Split text into overlapping chunks of `chunk_size` words.

    Args:
        text: raw text to split
        chunk_size: number of words per chunk
        chunk_overlap: number of words shared between consecutive chunks
                       (helps avoid cutting relevant info at chunk boundaries)

    Returns:
        List of text chunks.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    chunks = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break

    return chunks


def chunk_documents(
    documents: List[Dict[str, str]],
    chunk_size: int = 200,
    chunk_overlap: int = 40,
) -> List[Dict[str, str]]:
    """
    Chunk a list of loaded documents.

    Input:  [{"source": "notes.pdf", "text": "..."}]
    Output: [{"source": "notes.pdf", "chunk_id": 0, "text": "chunk text..."}]
    """
    all_chunks = []
    for doc in documents:
        pieces = chunk_text(doc["text"], chunk_size, chunk_overlap)
        for i, piece in enumerate(pieces):
            all_chunks.append(
                {
                    "source": doc["source"],
                    "chunk_id": i,
                    "text": piece,
                }
            )
    return all_chunks


if __name__ == "__main__":
    sample = "This is a sentence. " * 100
    chunks = chunk_text(sample, chunk_size=20, chunk_overlap=5)
    print(f"Produced {len(chunks)} chunks")
    print(chunks[0])
