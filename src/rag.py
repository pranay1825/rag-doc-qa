"""
rag.py
======
Step 3 of the RAG pipeline: given a user question, retrieve the most
relevant chunks from the vector store, stuff them into a prompt as
context, and ask an LLM to answer *using only that context*.

This is the "generation" half of Retrieval-Augmented Generation. The
retrieval half (vectorstore.py) already narrowed millions of possible
tokens down to a handful of relevant passages; this module's job is to
turn those passages + the question into a grounded, cited answer.

Why tell the model to only use the provided context?
-------------------------------------------------------
Without this instruction, a capable LLM will happily answer from its
own training knowledge, which defeats the purpose of RAG (you want
answers grounded in *your* documents) and can produce confident-sounding
answers that aren't actually supported by anything you uploaded. The
prompt below explicitly asks the model to say when it doesn't know,
and to cite which source chunk each part of the answer came from.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from src.vectorstore import SearchResult, VectorStore

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the \
provided document excerpts. Follow these rules:

1. Base your answer strictly on the excerpts below. Do not use outside knowledge.
2. If the excerpts don't contain enough information to answer, say so plainly \
instead of guessing.
3. When you use a fact from an excerpt, cite it inline like [Source: filename].
4. Keep the answer concise and directly responsive to the question."""


def _build_context(results: list[SearchResult]) -> str:
    blocks = []
    for i, r in enumerate(results, start=1):
        blocks.append(f"[Excerpt {i} — Source: {r.chunk.source}]\n{r.chunk.text}")
    return "\n\n".join(blocks)


@dataclass
class RagAnswer:
    answer: str
    sources: list[SearchResult]


def _call_anthropic(question: str, context: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5")

    message = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Document excerpts:\n\n{context}\n\nQuestion: {question}",
            }
        ],
    )
    # Current models can emit thinking blocks alongside text, so pick the text
    # blocks out rather than assuming content[0] is the answer.
    return "".join(b.text for b in message.content if b.type == "text")


def _call_openai(question: str, context: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Document excerpts:\n\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    return response.choices[0].message.content


def _call_ollama(question: str, context: str) -> str:
    import ollama

    model = os.environ.get("OLLAMA_MODEL", "llama3.1")
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    client = ollama.Client(host=host)
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Document excerpts:\n\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    return response["message"]["content"]


def answer_question(store: VectorStore, question: str, top_k: int = 4) -> RagAnswer:
    """The full RAG call: retrieve relevant chunks, then generate a grounded answer."""
    results = store.search(question, top_k=top_k)

    if not results:
        return RagAnswer(answer="I couldn't find anything relevant in the uploaded documents.", sources=[])

    context = _build_context(results)
    provider = os.environ.get("LLM_PROVIDER", "anthropic").lower()

    if provider == "anthropic":
        answer = _call_anthropic(question, context)
    elif provider == "openai":
        answer = _call_openai(question, context)
    elif provider == "ollama":
        answer = _call_ollama(question, context)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {provider!r} (expected 'anthropic', 'openai', or 'ollama')")

    return RagAnswer(answer=answer, sources=results)
