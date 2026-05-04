"""
main.py — FastAPI backend for the Multi-Document RAG Q&A System.

Endpoints:
  POST /ingest      — upload one or more PDFs for ingestion
  POST /query       — ask a question, get an answer with sources
  GET  /documents   — list all ingested documents
  DELETE /documents/{filename} — remove a document
  GET  /health      — liveness check
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import get_settings
from app.ingest import delete_document, ingest_documents, list_ingested_files
from app.rag_chain import answer_question

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Multi-Document RAG Q&A API",
    description="Upload PDFs and ask questions — answers include source filename and page number.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str

    class Config:
        json_schema_extra = {"example": {"question": "What are the key findings?"}}


class SourceDoc(BaseModel):
    source: str
    page: int | str
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceDoc]
    retrieved_count: int


class IngestResponse(BaseModel):
    ingested: dict[str, int]
    message: str


class DocumentInfo(BaseModel):
    filename: str
    chunks: int


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.post("/ingest", response_model=IngestResponse, tags=["Documents"])
async def ingest(files: List[UploadFile] = File(...)):
    """Upload one or more PDFs. They are chunked, embedded, and stored in ChromaDB."""
    settings = get_settings()
    os.makedirs(settings.upload_dir, exist_ok=True)

    saved_paths: list[str] = []
    try:
        for upload in files:
            if not upload.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail=f"'{upload.filename}' is not a PDF.")
            dest = os.path.join(settings.upload_dir, upload.filename)
            with open(dest, "wb") as f:
                shutil.copyfileobj(upload.file, f)
            saved_paths.append(dest)

        summary = ingest_documents(saved_paths)
        failed = [k for k, v in summary.items() if v == -1]
        if failed:
            raise HTTPException(
                status_code=500,
                detail=f"Ingestion failed for: {', '.join(failed)}",
            )

        return IngestResponse(
            ingested=summary,
            message=f"Successfully ingested {len(summary)} file(s).",
        )
    finally:
        for path in saved_paths:
            try:
                os.remove(path)
            except OSError:
                pass


@app.post("/query", response_model=QueryResponse, tags=["Q&A"])
def query(request: QueryRequest):
    """Ask a question. Returns an answer with source filenames and page numbers."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    result = answer_question(request.question)
    return QueryResponse(**result)


@app.get("/documents", response_model=List[DocumentInfo], tags=["Documents"])
def list_documents():
    """List all documents that have been ingested."""
    return list_ingested_files()


@app.delete("/documents/{filename}", tags=["Documents"])
def remove_document(filename: str):
    """Delete all chunks belonging to the specified document."""
    deleted = delete_document(filename)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
    return {"deleted_chunks": deleted, "filename": filename}
