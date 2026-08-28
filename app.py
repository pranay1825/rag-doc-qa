"""
app.py
======
Streamlit UI that ties the whole pipeline together:

  upload files -> ingest.py (load + chunk)
               -> vectorstore.py (embed + index)
  ask question -> vectorstore.py (retrieve)
               -> rag.py (generate grounded answer)

Run with:  streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.ingest import ingest_files
from src.rag import answer_question
from src.vectorstore import VectorStore

load_dotenv()

st.set_page_config(page_title="Document Q&A (RAG)", page_icon="📄")
st.title("📄 Document Q&A")
st.caption("Upload PDFs or text files, then ask questions grounded in their content.")

# Streamlit re-runs this whole script on every interaction, so we keep the
# vector store in st.session_state to avoid re-embedding on every click.
if "store" not in st.session_state:
    st.session_state.store = None
    st.session_state.indexed_files = []

with st.sidebar:
    st.header("1. Upload documents")
    uploaded = st.file_uploader(
        "PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Build index", disabled=not uploaded):
        with st.spinner("Reading, chunking, and embedding your documents..."):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                saved_paths = []
                for f in uploaded:
                    p = tmp_dir / f.name
                    p.write_bytes(f.getvalue())
                    saved_paths.append(p)

                chunks = ingest_files(saved_paths)
                store = VectorStore()
                store.build(chunks)

                st.session_state.store = store
                st.session_state.indexed_files = [f.name for f in uploaded]

        st.success(f"Indexed {len(st.session_state.indexed_files)} file(s) into "
                   f"{len(st.session_state.store.chunks)} chunks.")

    if st.session_state.indexed_files:
        st.write("**Indexed files:**")
        for name in st.session_state.indexed_files:
            st.write(f"- {name}")

st.header("2. Ask a question")
question = st.text_input("Your question", placeholder="What does the document say about...?")
top_k = st.slider("Number of source chunks to retrieve", min_value=1, max_value=8, value=4)

if st.button("Ask", type="primary", disabled=not question):
    if st.session_state.store is None:
        st.warning("Upload and index at least one document first.")
    else:
        with st.spinner("Retrieving relevant passages and generating an answer..."):
            try:
                result = answer_question(st.session_state.store, question, top_k=top_k)
            except Exception as e:
                st.error(f"Something went wrong calling the LLM: {e}")
                st.stop()

        st.subheader("Answer")
        # Escape $ so dollar amounts in the answer aren't parsed as LaTeX math.
        st.write(result.answer.replace("$", "\\$"))

        with st.expander(f"Sources ({len(result.sources)} chunks retrieved)"):
            for r in result.sources:
                st.markdown(f"**{r.chunk.source}** — similarity: `{r.score:.3f}`")
                st.text(r.chunk.text[:500] + ("..." if len(r.chunk.text) > 500 else ""))
                st.divider()
