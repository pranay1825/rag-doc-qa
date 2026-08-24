"""
vectorstore.py
==============
Step 2 of the RAG pipeline: turn text chunks into vectors ("embeddings")
and store them in a FAISS index so we can later search by meaning
instead of by exact keyword match.

What is an embedding?
----------------------
An embedding model maps a piece of text to a point in a high-dimensional
space (here, 384 dimensions) such that texts with similar *meaning* end
up close together in that space, even if they don't share any of the
same words. "How do I get a refund?" and "What's your return policy?"
land near each other even though only one word overlaps.

Why FAISS?
----------
FAISS (Facebook AI Similarity Search) is a library for finding the
nearest vectors to a query vector, fast, even across millions of
entries. For a small personal project a plain Python loop would also
work, but FAISS is the standard tool recruiters/collaborators expect to
see, and it scales if you throw more documents at it later.

Why sentence-transformers locally, instead of an embedding API?
------------------------------------------------------------------
Embeddings are computed once per document chunk and are cheap to
generate locally on CPU with a small model (all-MiniLM-L6-v2, ~80MB).
Keeping this step local means: no API key required just to index your
documents, no per-chunk API cost, and it works offline. We still use a
hosted LLM (see rag.py) for the final answer generation, where model
quality matters most.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.ingest import Chunk

_MODEL_NAME = "all-MiniLM-L6-v2"  # 384-dim, fast, good quality for short passages


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, higher = more relevant


class VectorStore:
    """A FAISS index paired with the Chunk metadata each vector represents."""

    def __init__(self, model_name: str = _MODEL_NAME):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self.index: faiss.Index | None = None
        self.chunks: list[Chunk] = []

    # -- building -----------------------------------------------------

    def build(self, chunks: list[Chunk]) -> None:
        """Embed every chunk and build a fresh FAISS index from scratch."""
        if not chunks:
            raise ValueError("No chunks to index — did ingestion find any documents?")

        self.chunks = chunks
        texts = [c.text for c in chunks]

        # normalize_embeddings=True makes cosine similarity == inner product,
        # which lets us use FAISS's fast IndexFlatIP (inner product) index.
        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    # -- searching ------------------------------------------------------

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        """Return the top_k chunks most semantically similar to `query`."""
        if self.index is None:
            raise RuntimeError("Index is empty — call build() or load() first.")

        query_vec = self._model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(SearchResult(chunk=self.chunks[idx], score=float(score)))
        return results

    # -- persistence ------------------------------------------------------

    def save(self, directory: Path) -> None:
        """Persist the FAISS index + chunk metadata so we don't re-embed every run."""
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        with open(directory / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    @classmethod
    def load(cls, directory: Path, model_name: str = _MODEL_NAME) -> "VectorStore":
        store = cls(model_name=model_name)
        store.index = faiss.read_index(str(directory / "index.faiss"))
        with open(directory / "chunks.pkl", "rb") as f:
            store.chunks = pickle.load(f)
        return store

    @staticmethod
    def exists(directory: Path) -> bool:
        return (directory / "index.faiss").exists() and (directory / "chunks.pkl").exists()
