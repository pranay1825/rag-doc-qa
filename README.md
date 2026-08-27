# 📄 Document Q&A - a Retrieval-Augmented Generation (RAG) app

Upload PDFs or text files, then ask questions about them in plain English.
The app finds the most relevant passages in your documents and asks an LLM
to answer using only that content, citing which file each fact came from.

Built with: Python, [Streamlit](https://streamlit.io) (UI), [sentence-transformers](https://www.sbert.net/)
(embeddings), [FAISS](https://github.com/facebookresearch/faiss) (vector search), and the
Anthropic API, OpenAI API, or a local [Ollama](https://ollama.com) model (answer generation).

## What is RAG, and why build this?

A plain LLM only knows what it was trained on, it can't answer questions
about a document you just wrote, a PDF you downloaded yesterday, or your
company's internal handbook. Fine-tuning a model on your documents is slow,
expensive, and has to be redone every time the documents change.

Retrieval-Augmented Generation (RAG): solves this differently instead of
teaching the model new facts, you fetch the relevant facts at question time
and hand them to the model as context. The pipeline has three stages:

1. Ingest & chunk - split your documents into small overlapping passages
   (`src/ingest.py`).
2. Embed & index - convert each passage into a vector that captures its
   meaning, and store those vectors in a searchable index (`src/vectorstore.py`).
3. Retrieve & generate - when you ask a question, find the passages whose
   vectors are closest to the question's vector, then ask an LLM to answer
   using only those passages (`src/rag.py`).

This is the same core pattern behind most real-world "chat with your data"
products, and it's a good project to have on GitHub because it touches
embeddings, vector search, prompt design, and app development all in one
place - while staying small enough to fully understand every line.

```
 ┌─────────────┐     ┌──────────────┐     ┌────────────────┐
 │  PDF / TXT   │────▶│  chunk text   │────▶│ embed + FAISS   │
 │  documents   │     │ (ingest.py)   │     │ (vectorstore.py)│
 └─────────────┘     └──────────────┘     └────────┬────────┘
                                                     │ nearest chunks
                                                     ▼
 ┌─────────────┐     ┌──────────────┐     ┌────────────────┐
 │   Answer     │◀────│   LLM call    │◀────│    question     │
 │ + citations  │     │  (rag.py)     │     │   (app.py)       │
 └─────────────┘     └──────────────┘     └────────────────┘
```

## Project structure

```
rag-doc-qa/
├── app.py                  # Streamlit UI — the entry point
├── src/
│   ├── ingest.py            # load PDFs/text, split into overlapping chunks
│   ├── vectorstore.py        # embed chunks, FAISS index, search, save/load
│   └── rag.py                # retrieval + prompt construction + LLM call
├── tests/
│   ├── test_ingest.py        # unit tests for chunking
│   └── test_vectorstore.py   # unit test for semantic search
├── sample_docs/
│   └── company_handbook.md   # a demo document to try the app on immediately
├── requirements.txt
├── .env.example              # copy to .env and add your API key
└── .gitignore
```

## Setup

1. Clone and enter the project (after you've pushed it to GitHub - see
below or just `cd` into it locally):

```bash
cd rag-doc-qa
```

2. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

3. Configure an LLM (embeddings and search are fully local/free either way).
Copy the example env file:

```bash
cp .env.example .env
```

Then open `.env` and set `LLM_PROVIDER` to `anthropic`, `openai`, or `ollama`:
- Anthropic (paid API key): https://console.anthropic.com/settings/keys
- OpenAI (paid API key): https://platform.openai.com/api-keys
- Ollama (free, runs locally, no key): install from https://ollama.com, run
  `ollama pull llama3.1`, then just leave `LLM_PROVIDER=ollama` — no key needed.

4. Run it:

```bash
streamlit run app.py
```

This opens the app in your browser (usually `http://localhost:8501`). In the
sidebar, upload one or more PDF/TXT/MD files — or try it immediately with the
included `sample_docs/company_handbook.md` — click **Build index**, then ask
a question like *"How many vacation days do employees get?"*

## Running the tests

```bash
pytest tests/ -v
```

`test_ingest.py` checks the chunking logic with no external dependencies.
`test_vectorstore.py` downloads the small embedding model (~80MB, one-time,
cached afterward) the first time it runs, so it needs internet access on
first run only.

## How each piece works

Chunking (`ingest.py`): Documents are split into ~350-word chunks with a
40-word overlap between consecutive chunks. Overlap prevents an idea that
straddles a chunk boundary from being cut in half and losing its meaning in
both halves.

Embeddings (`vectorstore.py`): Each chunk is converted to a 384-dimension
vector using `all-MiniLM-L6-v2`, a small model that runs on CPU in
milliseconds per chunk. It runs locally- no API key or per-document cost
just to index your files. Vectors are stored in a FAISS `IndexFlatIP` index,
which does an exact (not approximate) nearest-neighbor search - fast enough
for anything up to tens of thousands of chunks, which covers the vast
majority of personal/small-team document sets.

Retrieval + generation (`rag.py`): A question is embedded the same way,
FAISS returns the top-k closest chunks, and those chunks are inserted into a
prompt that instructs the LLM to answer only from the provided excerpts and
to say when it doesn't know - this is what keeps answers grounded instead of
hallucinated, and is the whole point of doing RAG instead of just asking the
LLM directly.

## Ideas for extending this project

- Swap `IndexFlatIP` for `IndexIVFFlat` or use a managed vector DB (Pinecone,
  Qdrant, Chroma) to handle much larger document sets.
- Add conversation memory so follow-up questions ("what about the second
  point?") work without repeating context.
- Show a highlighted snippet of exactly where in the source PDF each
  citation came from, instead of the first 500 characters of the chunk.
- Add a `Dockerfile` and a GitHub Actions workflow that runs `pytest` on
  every push - good evidence of engineering practice on your profile.
- Track retrieval quality with a small labeled eval set (question -> expected
  source chunk) so you can measure whether changes to chunk size or top-k
  actually help.

## Pushing this to GitHub

```bash
git init
git add .
git commit -m "Initial commit: RAG document Q&A app"
git branch -M main
git remote add origin https://github.com/<your-username>/rag-doc-qa.git
git push -u origin main
```

Note: `.env` (your real API key) is excluded by `.gitignore` and will never
be committed - only `.env.example` (with no key in it) is tracked.
