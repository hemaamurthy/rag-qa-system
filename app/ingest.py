"""
ingest.py — PDF ingestion pipeline.

Loads PDFs, splits them into chunks, embeds them, and upserts into ChromaDB.
Each chunk carries metadata: source filename + page number.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List

import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_community.embeddings import SentenceTransformerEmbeddings

from app.config import get_settings

logger = logging.getLogger(__name__)


def _get_chroma_client(settings) -> chromadb.HttpClient:
    return chromadb.HttpClient(
        host=settings.chroma_host,
        port=settings.chroma_port,
    )


def _get_embeddings(settings):
    return SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")


def load_and_split(pdf_path: str, chunk_size: int, chunk_overlap: int) -> List[Document]:
    """Load a PDF and split it into overlapping chunks, preserving page metadata."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()  # each page is a Document with metadata["page"]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)

    filename = Path(pdf_path).name
    for chunk in chunks:
        chunk.metadata["source"] = filename
        # PyPDFLoader sets page as 0-indexed int; normalise to 1-indexed string
        raw_page = chunk.metadata.get("page", 0)
        chunk.metadata["page"] = int(raw_page) + 1

    logger.info("Loaded '%s': %d pages → %d chunks", filename, len(pages), len(chunks))
    return chunks


def ingest_documents(pdf_paths: List[str]) -> dict:
    """
    Ingest a list of PDF file paths into ChromaDB.

    Returns a summary dict: {filename: chunk_count}.
    """
    settings = get_settings()
    embeddings = _get_embeddings(settings)
    client = _get_chroma_client(settings)

    collection = client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )

    summary: dict[str, int] = {}

    for pdf_path in pdf_paths:
        filename = Path(pdf_path).name
        try:
            chunks = load_and_split(pdf_path, settings.chunk_size, settings.chunk_overlap)

            # Remove existing chunks for this file to avoid duplicates
            existing = collection.get(where={"source": filename})
            if existing["ids"]:
                collection.delete(ids=existing["ids"])
                logger.info("Removed %d stale chunks for '%s'", len(existing["ids"]), filename)

            # Embed and upsert in batches of 100
            batch_size = 100
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i : i + batch_size]
                texts = [c.page_content for c in batch]
                metadatas = [c.metadata for c in batch]
                ids = [f"{filename}__chunk_{i + j}" for j, _ in enumerate(batch)]
                vectors = embeddings.embed_documents(texts)
                collection.upsert(
                    ids=ids,
                    embeddings=vectors,
                    documents=texts,
                    metadatas=metadatas,
                )

            summary[filename] = len(chunks)
            logger.info("Ingested '%s': %d chunks", filename, len(chunks))

        except Exception as exc:
            logger.error("Failed to ingest '%s': %s", filename, exc, exc_info=True)
            summary[filename] = -1  # sentinel for failure

    return summary


def list_ingested_files() -> List[dict]:
    """Return a list of unique ingested filenames with their chunk counts."""
    settings = get_settings()
    client = _get_chroma_client(settings)
    try:
        collection = client.get_collection(settings.chroma_collection)
    except Exception:
        return []

    result = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in result.get("metadatas") or []:
        src = meta.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1

    return [{"filename": k, "chunks": v} for k, v in sorted(counts.items())]


def delete_document(filename: str) -> int:
    """Delete all chunks for a given filename. Returns number of deleted chunks."""
    settings = get_settings()
    client = _get_chroma_client(settings)
    try:
        collection = client.get_collection(settings.chroma_collection)
    except Exception:
        return 0

    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
        logger.info("Deleted %d chunks for '%s'", len(existing["ids"]), filename)
        return len(existing["ids"])
    return 0
