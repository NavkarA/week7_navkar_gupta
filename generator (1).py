"""
generator.py
------------
Stage 7 of the RAG pipeline: Answer Generation.

Takes the user's question plus the retrieved context chunks and asks
a language model to produce a grounded answer.

Two modes are supported:
1. "gemini"     - calls the Google Gemini API (needs GEMINI_API_KEY env var)
2. "extractive" - a no-API-key fallback that just returns the most
                   relevant sentences from the retrieved chunks, so the
                   whole pipeline still works out of the box for testing.
"""

import os
import re
from typing import List, Dict


SYSTEM_PROMPT = """You are a helpful assistant answering questions using ONLY the provided context from the user's documents.

Rules:
- Base your answer strictly on the given context.
- If the context does not contain enough information to answer, say so clearly instead of guessing.
- Be concise and directly answer the question.
- When helpful, mention which source the information came from.
"""


def build_prompt(question: str, retrieved_chunks: List[Dict]) -> str:
    """Assemble the augmented prompt: question + retrieved context."""
    context_blocks = []
    for chunk, score in retrieved_chunks:
        context_blocks.append(
            f"[Source: {chunk['source']} | chunk #{chunk['chunk_id']} | relevance={score:.2f}]\n"
            f"{chunk['text']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    prompt = f"""Context from documents:

{context_text}

---

Question: {question}

Answer the question using only the context above."""
    return prompt


def generate_answer_gemini(
    question: str,
    retrieved_chunks: List[Dict],
    model: str = "gemini-2.5-flash",
) -> str:
    """Generate an answer using the Google Gemini API."""
    import google.generativeai as genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    genai.configure(api_key=api_key)

    prompt = build_prompt(question, retrieved_chunks)

    gen_model = genai.GenerativeModel(model_name=model, system_instruction=SYSTEM_PROMPT)
    response = gen_model.generate_content(prompt)
    return response.text


def generate_answer_extractive(question: str, retrieved_chunks: List[Dict]) -> str:
    """
    No-API-key fallback: naive extractive answer.

    Splits retrieved chunks into sentences and returns the sentences
    that share the most keywords with the question. Not as good as a
    real LLM, but demonstrates the retrieval half of RAG without
    external dependencies.
    """
    question_keywords = set(re.findall(r"\w+", question.lower())) - {
        "what", "is", "the", "a", "an", "of", "in", "how", "does", "do",
        "to", "for", "and", "are", "on", "this", "that",
    }

    scored_sentences = []
    for chunk, _ in retrieved_chunks:
        sentences = re.split(r"(?<=[.!?])\s+", chunk["text"])
        for sentence in sentences:
            sentence_words = set(re.findall(r"\w+", sentence.lower()))
            overlap = len(question_keywords & sentence_words)
            if overlap > 0:
                scored_sentences.append((overlap, sentence.strip(), chunk["source"]))

    if not scored_sentences:
        return (
            "I couldn't find a direct answer in the retrieved context. "
            "Try rephrasing the question, or set ANTHROPIC_API_KEY to use "
            "the full language-model generation mode."
        )

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    top_sentences = scored_sentences[:3]

    answer_lines = [f"- {sent} (source: {src})" for _, sent, src in top_sentences]
    return "Based on the retrieved context:\n" + "\n".join(answer_lines)


def generate_answer(
    question: str,
    retrieved_chunks: List[Dict],
    mode: str = "auto",
) -> str:
    """
    Main entry point. mode:
      - "gemini": force Gemini API
      - "extractive": force the no-API-key fallback
      - "auto": use Gemini API if GEMINI_API_KEY (or GOOGLE_API_KEY) is set, else fallback
    """
    if mode == "auto":
        has_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        mode = "gemini" if has_key else "extractive"

    if mode == "gemini":
        return generate_answer_gemini(question, retrieved_chunks)
    elif mode == "extractive":
        return generate_answer_extractive(question, retrieved_chunks)
    else:
        raise ValueError(f"Unknown generation mode: {mode}")
