"""
ingest.py
=========
Step 1 of the RAG pipeline: turn raw files (PDF, TXT, MD) into a list of
small, overlapping text "chunks" that we can later embed and search over.

Why chunk at all?
------------------
Embedding models and LLM context windows both work best with modestly
sized pieces of text. If you embed an entire 40-page PDF as one vector,
that vector is a blurry average of everything in the document — a search
for "refund policy" would match just as well (or badly) as a search for
"shipping times". Splitting the document into ~500-token chunks means
each vector represents one coherent idea, so similarity search actually
finds the right passage.

Why overlap chunks?
--------------------
If a sentence describing something important sits right at a chunk
boundary, hard-cutting the text could split that sentence in half and
lose its meaning in both halves. A small overlap (e.g. 50 tokens) keeps
enough shared context between adjacent chunks that this rarely happens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# We chunk by whitespace-split words rather than model-specific subword
# tokens (e.g. via tiktoken). This keeps the project dependency-light and
# network-independent — no encoding file to download on first run — at
# the cost of chunk sizes being an approximation of true LLM token counts
# (a word is ~1.3 tokens for English text on average, close enough for
# picking a chunk boundary).


@dataclass
class Chunk:
    """One retrievable unit of text plus where it came from."""

    text: str
    source: str  # file name
    chunk_id: int  # position within that file


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_document(path: Path) -> str:
    """Read a single file and return its raw text, regardless of format."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix in (".txt", ".md"):
        return _read_text(path)
    raise ValueError(f"Unsupported file type: {suffix} ({path.name})")


def clean_text(text: str) -> str:
    """Collapse excess whitespace left over from PDF extraction."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 350,
    chunk_overlap: int = 40,
) -> list[Chunk]:
    """
    Split `text` into overlapping chunks of roughly `chunk_size` words.

    We split once on whitespace, then slide a window over the word list
    (step = chunk_size - chunk_overlap) and re-join each window into a
    chunk of text. The overlap means the tail of one chunk reappears at
    the head of the next, so an idea sitting right on a boundary doesn't
    get orphaned in a way that loses its meaning.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - chunk_overlap
    chunks: list[Chunk] = []
    chunk_id = 0

    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunk_text_str = " ".join(window).strip()
        if chunk_text_str:
            chunks.append(Chunk(text=chunk_text_str, source=source, chunk_id=chunk_id))
            chunk_id += 1
        if start + chunk_size >= len(words):
            break

    return chunks


def ingest_files(paths: list[Path], chunk_size: int = 500, chunk_overlap: int = 50) -> list[Chunk]:
    """Load + clean + chunk every file in `paths`. Returns one flat list of Chunks."""
    all_chunks: list[Chunk] = []
    for path in paths:
        raw = load_document(path)
        cleaned = clean_text(raw)
        if not cleaned:
            continue
        all_chunks.extend(chunk_text(cleaned, source=path.name, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks


def ingest_directory(directory: Path, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Chunk]:
    """Convenience wrapper: ingest every supported file in a folder."""
    supported = {".pdf", ".txt", ".md"}
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in supported)
    return ingest_files(paths, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
