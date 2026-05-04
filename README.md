# 🧠 DocMind — Multi-Document RAG Q&A System

A production-ready Retrieval-Augmented Generation (RAG) pipeline that lets you upload multiple PDFs and ask natural-language questions. Every answer cites the **source filename and page number** from which it was derived.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│  User Browser                                                │
│   └── Streamlit UI  (:8501)                                  │
│         │                                                    │
│         ▼                                                    │
│   FastAPI Backend  (:8000)                                   │
│    ├── /ingest   → PyPDF → Splitter → OpenAI Embeddings      │
│    │                             └──► ChromaDB (:8001)       │
│    └── /query    → Embed query → ChromaDB retrieval          │
│                          └──► OpenAI GPT → Answer + Citations│
└──────────────────────────────────────────────────────────────┘
```

**Tech stack:** Python 3.11 · FastAPI · LangChain · ChromaDB · OpenAI API · Streamlit · Docker

---

## Quick Start

### 1. Clone and configure

```bash
git clone <repo-url>
cd rag-qa-system
cp .env.example .env
```

Edit `.env` and set your `OPENAI_API_KEY`:

```dotenv
OPENAI_API_KEY=sk-...
```

### 2. Start all services

```bash
docker compose up --build
```

| Service   | URL                       |
|-----------|---------------------------|
| UI        | http://localhost:8501     |
| API docs  | http://localhost:8000/docs|
| ChromaDB  | http://localhost:8001     |

### 3. Use it

1. Open **http://localhost:8501**
2. Upload PDFs using the sidebar uploader
3. Click **Ingest Documents**
4. Type any question in the chat box
5. Get an answer with source citations

---

## Project Structure

```
rag-qa-system/
├── app/
│   ├── __init__.py
│   ├── config.py          # Pydantic settings (reads .env)
│   ├── ingest.py          # PDF loading, chunking, embedding, ChromaDB upsert
│   ├── rag_chain.py       # Retrieval + LLM chain, returns answer + sources
│   └── main.py            # FastAPI routes
├── streamlit_app.py        # Streamlit chat UI
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## API Reference

### `POST /ingest`
Upload one or more PDF files.

```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@report.pdf" \
  -F "files=@manual.pdf"
```

Response:
```json
{
  "ingested": {"report.pdf": 42, "manual.pdf": 87},
  "message": "Successfully ingested 2 file(s)."
}
```

### `POST /query`
Ask a question.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key recommendations?"}'
```

Response:
```json
{
  "answer": "The report recommends… [source: report.pdf, page 7]",
  "sources": [
    {
      "source": "report.pdf",
      "page": 7,
      "score": 0.87,
      "excerpt": "…relevant text…"
    }
  ],
  "retrieved_count": 5
}
```

### `GET /documents`
List all ingested documents.

### `DELETE /documents/{filename}`
Remove a document and all its chunks.

---

## Configuration

All settings are controlled via `.env`. Key options:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *required* | Your OpenAI key |
| `OPENAI_MODEL` | `gpt-4o` | LLM used for answering |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `MAX_RETRIEVAL_DOCS` | `5` | Top-k chunks retrieved |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.3` | Minimum cosine similarity |

---

## Running Without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY

# Start ChromaDB locally (Docker required for ChromaDB)
docker run -p 8001:8000 chromadb/chroma:0.5.3

# Update .env: CHROMA_HOST=localhost

# FastAPI
uvicorn app.main:app --reload --port 8000

# Streamlit (new terminal)
API_BASE_URL=http://localhost:8000 streamlit run streamlit_app.py
```

---

## How It Works

1. **Ingest**: PDFs are loaded page-by-page with `PyPDFLoader`. Each page is split into overlapping chunks with `RecursiveCharacterTextSplitter`. Chunks are embedded via `text-embedding-3-small` and upserted into ChromaDB with `{source, page}` metadata.

2. **Query**: The user's question is embedded with the same model. ChromaDB returns the top-k most similar chunks (filtered by cosine similarity threshold). The chunks are passed as context to GPT-4o with a prompt that instructs it to cite `[source: <file>, page <n>]` inline.

3. **Sources**: The API returns both the LLM answer and a structured list of source documents with filename, page, similarity score, and a text excerpt.

---

## License

MIT
