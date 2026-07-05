"""
rag_pipeline.py
----------------
Ties every stage together into a single RAGPipeline class:

  1. Document Ingestion   -> document_loader.py
  2. Text Chunking        -> chunker.py
  3/4. Embedding + Vector DB -> vector_store.py
  5/6. Query -> Retrieval -> vector_store.py
  7. Answer Generation    -> generator.py
"""

from typing import List, Dict, Tuple

from document_loader import load_documents_from_folder
from chunker import chunk_documents
from vector_store import VectorStore
from generator import generate_answer


class RAGPipeline:
    def __init__(
        self,
        chunk_size: int = 200,
        chunk_overlap: int = 40,
        embedding_backend: str = "tfidf",
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 4,
        generation_mode: str = "auto",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.generation_mode = generation_mode
        self.store = VectorStore(backend=embedding_backend, model_name=embedding_model)

    def ingest(self, folder: str) -> None:
        """Load documents from a folder, chunk them, and build the vector index."""
        print(f"[pipeline] Loading documents from '{folder}'...")
        documents = load_documents_from_folder(folder)
        print(f"[pipeline] Loaded {len(documents)} document(s).")

        print("[pipeline] Chunking text...")
        chunks = chunk_documents(documents, self.chunk_size, self.chunk_overlap)
        print(f"[pipeline] Created {len(chunks)} chunk(s).")

        print("[pipeline] Building embedding index...")
        self.store.build_index(chunks)

    def save_index(self, folder: str) -> None:
        self.store.save(folder)

    def load_index(self, folder: str) -> None:
        self.store.load(folder)

    def retrieve(self, question: str) -> List[Tuple[Dict, float]]:
        """Retrieve the most relevant chunks for a question."""
        return self.store.search(question, top_k=self.top_k)

    def answer(self, question: str) -> Dict:
        """
        Full query -> retrieve -> generate flow.

        Returns a dict with the answer text and the supporting sources,
        so callers can display citations alongside the answer.
        """
        retrieved = self.retrieve(question)
        answer_text = generate_answer(question, retrieved, mode=self.generation_mode)

        sources = [
            {"source": c["source"], "chunk_id": c["chunk_id"], "score": round(s, 3)}
            for c, s in retrieved
        ]
        return {"question": question, "answer": answer_text, "sources": sources}
