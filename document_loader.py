"""
document_loader.py
-------------------
Stage 1 of the RAG pipeline: Document Ingestion.

Loads documents (PDF or plain text) from disk and converts them
into raw text strings, tagged with their source filename.
"""

from pathlib import Path
from typing import List, Dict

from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_pdf(path: Path) -> str:
    """Extract raw text from a PDF file, page by page."""
    reader = PdfReader(str(path))
    pages_text = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text)
    return "\n".join(pages_text)


def load_text_file(path: Path) -> str:
    """Read a plain text or markdown file."""
    return path.read_text(encoding="utf-8", errors="ignore")


def load_document(path: Path) -> str:
    """Dispatch to the correct loader based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    elif suffix in (".txt", ".md"):
        return load_text_file(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def load_documents_from_folder(folder: str) -> List[Dict[str, str]]:
    """
    Load every supported document in a folder.

    Returns a list of dicts: [{"source": filename, "text": raw_text}, ...]
    """
    folder_path = Path(folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    documents = []
    for file_path in sorted(folder_path.iterdir()):
        if file_path.suffix.lower() in SUPPORTED_EXTENSIONS and file_path.is_file():
            try:
                text = load_document(file_path)
                if text.strip():
                    documents.append({"source": file_path.name, "text": text})
                else:
                    print(f"[warn] No extractable text in {file_path.name}, skipping.")
            except Exception as e:
                print(f"[warn] Failed to load {file_path.name}: {e}")

    if not documents:
        raise ValueError(
            f"No supported documents (.pdf, .txt, .md) found in '{folder}'."
        )

    return documents


if __name__ == "__main__":
    # Quick manual test
    import sys
    docs = load_documents_from_folder(sys.argv[1] if len(sys.argv) > 1 else "./documents")
    for d in docs:
        print(f"{d['source']}: {len(d['text'])} characters loaded")
