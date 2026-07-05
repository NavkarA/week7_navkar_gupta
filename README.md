# RAG Document Question Answering System

A simple, working Retrieval-Augmented Generation (RAG) pipeline that answers
questions from your own documents (PDF, `.txt`, `.md`) instead of relying only
on a language model's built-in knowledge.

## How it works

```
documents/*.pdf,*.txt  →  document_loader.py   (Stage 1: Ingestion)
                        →  chunker.py            (Stage 2: Chunking)
                        →  vector_store.py        (Stage 3/4: Embed + Index)

user question           →  vector_store.py        (Stage 5/6: Query + Retrieve)
                        →  generator.py            (Stage 7: Generate answer)
```

| File | Responsibility |
|---|---|
| `document_loader.py` | Loads PDFs/text files from a folder into raw text |
| `chunker.py` | Splits text into overlapping word-based chunks |
| `vector_store.py` | Embeds chunks, stores them in a FAISS index, does similarity search |
| `generator.py` | Builds the augmented prompt and calls a language model for the final answer |
| `rag_pipeline.py` | Wires all stages together into one `RAGPipeline` class |
| `main.py` | Command-line interface |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Put your documents in a folder (a `documents/` folder with a sample file is
included), then:

```bash
# Interactive mode — ask multiple questions
python main.py --docs ./documents

# One-shot question
python main.py --docs ./documents --question "What is the main idea of the document?"

# Save the index so you don't have to re-embed every time
python main.py --docs ./documents --index ./saved_index --question "..."

# Reuse a saved index later (skips re-ingestion/re-embedding)
python main.py --index ./saved_index --question "Another question"
```

## Embedding backends (`--embedding-backend`)

- **`tfidf`** (default) — scikit-learn TF-IDF vectors. Works fully offline,
  no model download. Good for getting started immediately, but only captures
  keyword overlap, not deep meaning.
- **`sbert`** — real semantic embeddings via `sentence-transformers`
  (`all-MiniLM-L6-v2`). Much better retrieval quality, but downloads a small
  model from Hugging Face the first time you run it, so it needs internet
  access.

```bash
python main.py --docs ./documents --embedding-backend sbert --question "..."
```

## Answer generation modes (`--mode`)

- **`auto`** (default) — uses the Claude API if `ANTHROPIC_API_KEY` is set in
  your environment, otherwise falls back to `extractive`.
- **`anthropic`** — always calls Claude. Requires:
  ```bash
  export ANTHROPIC_API_KEY=sk-ant-...
  ```
- **`extractive`** — no API key needed. Returns the most keyword-relevant
  sentences from the retrieved chunks directly, so you can test the full
  retrieval pipeline without any external LLM call.

## Tuning retrieval

```bash
python main.py --docs ./documents \
  --chunk-size 250 \
  --chunk-overlap 50 \
  --top-k 5 \
  --question "..."
```

- `--chunk-size`: words per chunk (smaller = more precise, larger = more context)
- `--chunk-overlap`: words shared between consecutive chunks (prevents losing
  info at chunk boundaries)
- `--top-k`: how many chunks to retrieve per question

## Example

```bash
$ python main.py --docs ./documents --question "What are the main stages of a RAG pipeline?"

Q: What are the main stages of a RAG pipeline?
----------------------------------------------------------------------
The RAG pipeline has three main stages: retrieval, augmentation, and
generation. In retrieval, the query is embedded and compared against the
document database. In augmentation, the retrieved chunks are added to the
prompt. In generation, the language model produces an answer grounded in
that retrieved context. (source: sample_notes.txt)
----------------------------------------------------------------------
Sources used:
  - sample_notes.txt (chunk #0, relevance=0.812)
```

## Ideas for improvement (from the project brief)

- Swap word-based chunking for sentence-aware or recursive character splitting
- Add hybrid search: combine TF-IDF/keyword search with semantic (sbert) search
- Add a re-ranking step (e.g. a cross-encoder) after initial retrieval
- Try different embedding models or a different vector database (Chroma, Pinecone)
- Support more document formats (docx, HTML, CSV)
