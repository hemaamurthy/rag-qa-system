"""
streamlit_app.py — Streamlit UI for the Multi-Document RAG Q&A System.

Connects to the FastAPI backend running at http://localhost:8000.
"""

import os
import time
from io import BytesIO
from typing import List

import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="DocMind — Multi-Document Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

.main-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2.4rem;
    font-weight: 600;
    color: #0f172a;
    letter-spacing: -0.03em;
    margin-bottom: 0;
}
.main-subtitle {
    font-size: 1rem;
    color: #64748b;
    margin-top: 0.25rem;
    margin-bottom: 2rem;
}
.answer-box {
    background: #f8fafc;
    border-left: 4px solid #6366f1;
    border-radius: 0 8px 8px 0;
    padding: 1.25rem 1.5rem;
    font-size: 0.97rem;
    line-height: 1.7;
    color: #0f172a;
    margin-top: 1rem;
}
.source-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.875rem;
}
.source-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    color: #6366f1;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.source-excerpt {
    color: #475569;
    margin-top: 0.3rem;
    line-height: 1.5;
    font-style: italic;
}
.score-badge {
    display: inline-block;
    background: #ede9fe;
    color: #5b21b6;
    border-radius: 999px;
    padding: 0.1rem 0.55rem;
    font-size: 0.72rem;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    float: right;
}
.doc-chip {
    display: inline-block;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 0.2rem 0.6rem;
    font-size: 0.8rem;
    color: #334155;
    margin: 0.2rem;
    font-family: 'IBM Plex Mono', monospace;
}
.stButton>button {
    background: #6366f1;
    color: white;
    border: none;
    border-radius: 6px;
    font-family: 'IBM Plex Sans', sans-serif;
    font-weight: 600;
}
.stButton>button:hover {
    background: #4f46e5;
    border: none;
}
hr {
    border-color: #e2e8f0;
    margin: 1.5rem 0;
}
</style>
""",
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def api_health() -> bool:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def api_ingest(files) -> dict:
    file_tuples = [("files", (f.name, f.getvalue(), "application/pdf")) for f in files]
    r = requests.post(f"{API_BASE}/ingest", files=file_tuples, timeout=120)
    r.raise_for_status()
    return r.json()


def api_query(question: str) -> dict:
    r = requests.post(
        f"{API_BASE}/query",
        json={"question": question},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def api_list_docs() -> List[dict]:
    r = requests.get(f"{API_BASE}/documents", timeout=10)
    r.raise_for_status()
    return r.json()


def api_delete_doc(filename: str) -> dict:
    r = requests.delete(f"{API_BASE}/documents/{filename}", timeout=10)
    r.raise_for_status()
    return r.json()


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🧠 DocMind")

    # API status
    status_ok = api_health()
    if status_ok:
        st.success("API connected", icon="✅")
    else:
        st.error("API unreachable", icon="❌")

    st.markdown("---")
    st.markdown("#### 📄 Upload PDFs")

    uploaded = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded and st.button("Ingest Documents", use_container_width=True):
        with st.spinner("Embedding and storing chunks…"):
            try:
                result = api_ingest(uploaded)
                st.success(result["message"])
                for fname, chunks in result["ingested"].items():
                    st.markdown(f"- `{fname}` → **{chunks}** chunks")
                st.cache_data.clear()
            except requests.HTTPError as e:
                st.error(f"Ingestion error: {e.response.text}")
            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("#### 🗂 Ingested Documents")

    @st.cache_data(ttl=10)
    def get_docs():
        try:
            return api_list_docs()
        except Exception:
            return []

    docs = get_docs()
    if docs:
        for doc in docs:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"<span class='doc-chip'>{doc['filename']}</span>", unsafe_allow_html=True)
                st.caption(f"{doc['chunks']} chunks")
            with col2:
                if st.button("✕", key=f"del_{doc['filename']}", help="Delete this document"):
                    try:
                        api_delete_doc(doc["filename"])
                        st.cache_data.clear()
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
    else:
        st.caption("No documents ingested yet.")


# ──────────────────────────────────────────────
# Main panel
# ──────────────────────────────────────────────

st.markdown("<h1 class='main-title'>Multi-Document Q&A</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='main-subtitle'>Upload PDFs in the sidebar, then ask questions below. "
    "Answers include source filenames and page numbers.</p>",
    unsafe_allow_html=True,
)

# Chat history
if "history" not in st.session_state:
    st.session_state.history = []

# Replay history
for entry in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        st.markdown(f"<div class='answer-box'>{entry['answer']}</div>", unsafe_allow_html=True)
        if entry.get("sources"):
            with st.expander(f"📎 {len(entry['sources'])} source(s) used"):
                for src in entry["sources"]:
                    st.markdown(
                        f"""<div class='source-card'>
  <span class='source-header'>📄 {src['source']}  —  Page {src['page']}</span>
  <span class='score-badge'>score {src['score']:.2f}</span>
  <div class='source-excerpt'>{src['excerpt']}…</div>
</div>""",
                        unsafe_allow_html=True,
                    )

# Input
question = st.chat_input("Ask a question about your documents…")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating answer…"):
            try:
                result = api_query(question)
                answer = result["answer"]
                sources = result["sources"]
                st.markdown(f"<div class='answer-box'>{answer}</div>", unsafe_allow_html=True)

                if sources:
                    with st.expander(f"📎 {len(sources)} source(s) used"):
                        for src in sources:
                            st.markdown(
                                f"""<div class='source-card'>
  <span class='source-header'>📄 {src['source']}  —  Page {src['page']}</span>
  <span class='score-badge'>score {src['score']:.2f}</span>
  <div class='source-excerpt'>{src['excerpt']}…</div>
</div>""",
                                unsafe_allow_html=True,
                            )
                else:
                    st.info("No relevant chunks were retrieved. Try rephrasing your question.")

                st.session_state.history.append(
                    {"question": question, "answer": answer, "sources": sources}
                )
            except requests.HTTPError as e:
                st.error(f"API error: {e.response.text}")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

if st.session_state.history:
    if st.button("🗑 Clear chat history", use_container_width=False):
        st.session_state.history = []
        st.rerun()
