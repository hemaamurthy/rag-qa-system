from __future__ import annotations
import logging
from typing import List
import chromadb
from groq import Groq
from langchain_core.documents import Document
from langchain_community.embeddings import SentenceTransformerEmbeddings
from app.config import get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise document analyst. Answer using ONLY the provided context.
1. Cite every claim as [source: <filename>, page <n>]
2. If context is insufficient, say so.
3. Use bullet points for multi-part answers."""

def _format_docs(docs):
    parts = []
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[source: {src}, page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)

def retrieve(query, k=None):
    settings = get_settings()
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    try:
        collection = client.get_collection(settings.chroma_collection)
    except Exception as exc:
        logger.error("Collection not found: %s", exc)
        return []
    k = k or settings.max_retrieval_docs
    query_vector = embeddings.embed_query(query)
    results = collection.query(query_embeddings=[query_vector], n_results=min(k, collection.count() or 1), include=["documents", "metadatas", "distances"])
    docs = []
    for text, meta, distance in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        similarity = 1.0 - distance
        if similarity >= settings.retrieval_score_threshold:
            docs.append(Document(page_content=text, metadata={**meta, "score": round(similarity, 4)}))
    return docs

def answer_question(question):
    settings = get_settings()
    docs = retrieve(question)
    if not docs:
        return {"answer": "I couldn't find relevant information in the uploaded documents.", "sources": [], "retrieved_count": 0}
    client = Groq(api_key=settings.groq_api_key)
    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT + f"\n\nContext:\n{_format_docs(docs)}"},
            {"role": "user", "content": question},
        ],
        temperature=0,
        max_tokens=1024,
    )
    answer = response.choices[0].message.content
    sources = [{"source": d.metadata.get("source", "unknown"), "page": d.metadata.get("page", "?"), "score": d.metadata.get("score", 0.0), "excerpt": d.page_content[:300].strip()} for d in docs]
    return {"answer": answer, "sources": sources, "retrieved_count": len(docs)}