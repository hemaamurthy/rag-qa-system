# 🧠 DocMind — Multi-Document RAG Q&A System
 
A production-ready Retrieval-Augmented Generation (RAG) pipeline that lets you upload multiple PDFs and ask natural-language questions. Every answer cites the **source filename and page number**.
 
## 🚀 Demo
 
Upload any PDF → Ask questions → Get answers with citations like `[source: report.pdf, page 7]`
 
---
 
## 🛠 Tech Stack
 
| Layer | Technology |
|---|---|
| LLM | Groq (Llama 3.3-70b) — Free |
| Embeddings | Sentence Transformers (local) — Free |
| Vector DB | ChromaDB (local) — Free |
| Backend | FastAPI |
| Frontend | Streamlit |
| Language | Python 3.11 |
 
> 💡 **Completely free to run** — no OpenAI or paid API needed!
 
---
 
## 📁 Project Structure
 
```
rag-qa-system/
├── app/
│   ├── config.py         # Settings from .env
│   ├── ingest.py         # PDF loading, chunking, embedding
│   ├── rag_chain.py      # Retrieval + Groq LLM chain
│   └── main.py           # FastAPI routes
├── streamlit_app.py      # Chat UI
├── requirements.txt
├── .env.example
└── README.md
```
 
---
 
## ⚙️ Setup & Installation
 
### 1. Clone the repo
```bash
git clone https://github.com/hemaamurthy/rag-qa-system.git
cd rag-qa-system
```
 
### 2. Create virtual environment
```bash
python -m venv venv
 
# Windows
venv\Scripts\activate
 
# Mac/Linux
source venv/bin/activate
```
 
### 3. Install dependencies
```bash
pip install -r requirements.txt
pip install groq sentence-transformers
```
 
### 4. Set up environment
```bash
cp .env.example .env
```
 
Edit `.env` and add your Groq API key (free at [console.groq.com](https://console.groq.com)):
```
GROQ_API_KEY=your-groq-api-key-here
GROQ_MODEL=llama-3.3-70b-versatile
OPENAI_API_KEY=dummy
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
CHROMA_HOST=localhost
CHROMA_PORT=8001
RETRIEVAL_SCORE_THRESHOLD=0.1
UPLOAD_DIR=./uploads
```
 
---
 
## ▶️ Running the App
 
Open **3 terminals** and run one command in each:
 
**Terminal 1 — ChromaDB:**
```bash
chroma run --host localhost --port 8001 --path ./chroma_data
```
 
**Terminal 2 — FastAPI:**
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
 
**Terminal 3 — Streamlit:**
```bash
streamlit run streamlit_app.py
```
 
Open **http://localhost:8501** in your browser.
 
---
 
## 💡 How to Use
 
1. Upload one or more PDFs using the sidebar
2. Click **Ingest Documents**
3. Type your question in the chat box
4. Get answers with source citations!
---
 
## 🔌 API Endpoints
 
| Method | Endpoint | Description |
|---|---|---|
| POST | `/ingest` | Upload and ingest PDFs |
| POST | `/query` | Ask a question |
| GET | `/documents` | List ingested documents |
| DELETE | `/documents/{filename}` | Remove a document |
| GET | `/health` | Health check |
 
API docs available at: `http://localhost:8000/docs`
 
---
 
## 🧠 How It Works
 
1. **Ingest** — PDFs are split into chunks, embedded using Sentence Transformers and stored in ChromaDB
2. **Retrieve** — User question is embedded and top matching chunks are fetched
3. **Answer** — Chunks are sent to Groq's Llama 3.3-70b with a citation-enforcing prompt
4. **Cite** — Every answer includes `[source: filename, page n]`
---
 
## 📄 License
 
MIT
 