"""
vector_store.py
----------------
Stages 3 & 4 of the RAG pipeline: Embedding Creation + Vector Database.

Supports two embedding backends:

  - "tfidf"   : scikit-learn TF-IDF vectors. No model download required,
                works fully offline. Good default for getting the whole
                pipeline running immediately. Captures keyword overlap
                rather than deep semantic meaning.

  - "sbert"   : sentence-transformers (e.g. "all-MiniLM-L6-v2"). True
                semantic embeddings, much better retrieval quality, but
                requires downloading the model from Hugging Face the
                first time (needs internet access).

Both backends are stored in a FAISS index for fast similarity search,
alongside chunk metadata so retrieved vectors can be mapped back to
their original text.
"""

import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import faiss


DEFAULT_SBERT_MODEL = "all-MiniLM-L6-v2"


class VectorStore:
    def __init__(self, backend: str = "tfidf", model_name: Optional[str] = None):
        """
        Args:
            backend: "tfidf" (default, offline) or "sbert" (semantic, needs download)
            model_name: only used when backend == "sbert"
        """
        self.backend = backend
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[Dict] = []
        self._vectorizer = None  # used only for tfidf backend
        self._sbert_model = None  # used only for sbert backend

        if backend == "sbert":
            from sentence_transformers import SentenceTransformer

            model_name = model_name or DEFAULT_SBERT_MODEL
            print(f"[vector_store] Loading sentence-transformers model '{model_name}'...")
            self._sbert_model = SentenceTransformer(model_name)
        elif backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._vectorizer = TfidfVectorizer(stop_words="english")
        else:
            raise ValueError(f"Unknown backend: {backend}. Use 'tfidf' or 'sbert'.")

    # ---------- Embedding ----------

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """L2-normalize so inner product == cosine similarity."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        return vectors / norms

    def embed_corpus(self, texts: List[str]) -> np.ndarray:
        """Fit (if needed) and embed the initial corpus of chunk texts."""
        if self.backend == "sbert":
            vectors = self._sbert_model.encode(
                texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True
            )
            return vectors.astype("float32")
        else:  # tfidf
            matrix = self._vectorizer.fit_transform(texts).toarray().astype("float32")
            return self._normalize(matrix)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query using the already-fitted vectorizer/model."""
        if self.backend == "sbert":
            vec = self._sbert_model.encode(
                [text], convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True
            )
            return vec.astype("float32")
        else:  # tfidf
            matrix = self._vectorizer.transform([text]).toarray().astype("float32")
            return self._normalize(matrix)

    # ---------- Index building ----------

    def build_index(self, chunks: List[Dict]) -> None:
        """
        Embed all chunks and build a FAISS index.

        chunks: [{"source": ..., "chunk_id": ..., "text": ...}, ...]
        """
        if not chunks:
            raise ValueError("No chunks provided to build the index.")

        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        vectors = self.embed_corpus(texts)

        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # inner product = cosine sim (vectors normalized)
        self.index.add(vectors)
        print(f"[vector_store] Indexed {len(chunks)} chunks (backend={self.backend}, dim={dim}).")

    # ---------- Retrieval ----------

    def search(self, query: str, top_k: int = 4) -> List[Tuple[Dict, float]]:
        """
        Find the top_k most relevant chunks for a query.

        Returns list of (chunk_dict, similarity_score) sorted by relevance.
        """
        if self.index is None:
            raise RuntimeError("Index has not been built yet. Call build_index() first.")

        query_vec = self.embed_query(query)
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    # ---------- Persistence ----------

    def save(self, folder: str) -> None:
        """Save the FAISS index, chunk metadata, and vectorizer/backend info to disk."""
        folder_path = Path(folder)
        folder_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder_path / "index.faiss"))
        with open(folder_path / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        with open(folder_path / "meta.pkl", "wb") as f:
            pickle.dump({"backend": self.backend, "vectorizer": self._vectorizer}, f)
        print(f"[vector_store] Saved index + metadata to '{folder}'.")

    def load(self, folder: str) -> None:
        """Load a previously saved FAISS index, chunk metadata, and vectorizer."""
        folder_path = Path(folder)
        self.index = faiss.read_index(str(folder_path / "index.faiss"))
        with open(folder_path / "chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)
        with open(folder_path / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
            self.backend = meta["backend"]
            if self.backend == "tfidf":
                self._vectorizer = meta["vectorizer"]
        print(f"[vector_store] Loaded index with {len(self.chunks)} chunks from '{folder}' (backend={self.backend}).")
