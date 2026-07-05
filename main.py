"""
main.py
-------
Command-line interface for the RAG Document Question Answering system.

Usage:
    # Build the index from a folder of documents, then ask questions interactively
    python main.py --docs ./documents

    # Ask a single question and exit (useful for scripting)
    python main.py --docs ./documents --question "What is the main idea?"

    # Reuse a previously built index instead of re-embedding everything
    python main.py --index ./saved_index --question "..."
"""

import argparse
from pathlib import Path

from rag_pipeline import RAGPipeline


def print_result(result: dict) -> None:
    print("\n" + "=" * 70)
    print(f"Q: {result['question']}")
    print("-" * 70)
    print(result["answer"])
    print("-" * 70)
    print("Sources used:")
    for s in result["sources"]:
        print(f"  - {s['source']} (chunk #{s['chunk_id']}, relevance={s['score']})")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="RAG Document Question Answering")
    parser.add_argument("--docs", type=str, help="Folder containing PDFs/txt/md files to ingest")
    parser.add_argument("--index", type=str, help="Folder to save/load a persisted vector index")
    parser.add_argument("--question", type=str, help="Ask a single question and exit")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve")
    parser.add_argument("--chunk-size", type=int, default=200, help="Words per chunk")
    parser.add_argument("--chunk-overlap", type=int, default=40, help="Overlapping words between chunks")
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "gemini", "extractive"],
        help="Generation mode: auto (default), gemini (needs GEMINI_API_KEY), or extractive (no API key)",
    )
    parser.add_argument(
        "--embedding-backend",
        type=str,
        default="tfidf",
        choices=["tfidf", "sbert"],
        help="tfidf (default, fully offline) or sbert (real semantic embeddings, downloads a model)",
    )
    args = parser.parse_args()

    if not args.docs and not args.index:
        parser.error("You must provide either --docs (to build a new index) or --index (to load a saved one).")

    pipeline = RAGPipeline(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
        generation_mode=args.mode,
        embedding_backend=args.embedding_backend,
    )

    if args.docs:
        pipeline.ingest(args.docs)
        if args.index:
            pipeline.save_index(args.index)
    elif args.index:
        pipeline.load_index(args.index)

    if args.question:
        result = pipeline.answer(args.question)
        print_result(result)
    else:
        print("\nRAG system ready. Type a question, or 'exit' to quit.\n")
        while True:
            try:
                question = input("Ask> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break
            result = pipeline.answer(question)
            print_result(result)


if __name__ == "__main__":
    main()