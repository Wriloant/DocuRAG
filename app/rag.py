"""
RAG orchestration -- ties every phase together.

ingest_file:  OCR/extract -> per-page language detect -> chunk -> embed -> store
search:       embed query -> hybrid (filter + vector) retrieve -> generate answer
"""
from __future__ import annotations

from pathlib import Path

from .chunking import chunk_text
from .embeddings import get_embedder
from .language import detect_language
from .llm import generate_answer
from .ocr import extract_file
from .store import get_store


def ingest_file(path: str | Path, filename: str,
                doc_type: str | None = None,
                doc_date: int | None = None) -> dict:
    pages = extract_file(path)                       # [(page_no, text), ...]
    full_text = "\n\n".join(t for _, t in pages).strip()
    if not full_text:
        raise ValueError("No text could be extracted from the document.")

    doc_language = detect_language(full_text)

    chunks: list[str] = []
    chunk_meta: list[dict] = []
    for page_no, text in pages:
        for ch in chunk_text(text):
            chunks.append(ch)
            chunk_meta.append({"page": page_no, "language": detect_language(ch)})

    embedder = get_embedder()
    embeddings = embedder.encode(chunks)

    store = get_store()
    doc_id = store.add_document(
        filename=filename, doc_type=doc_type, doc_date=doc_date,
        language=doc_language, num_pages=len(pages), full_text=full_text,
        chunks=chunks, embeddings=embeddings, chunk_meta=chunk_meta,
    )
    return {"doc_id": doc_id, "filename": filename, "language": doc_language,
            "pages": len(pages), "chunks": len(chunks),
            "chars": len(full_text), "embedder": embedder.name}


def search(query: str, *, language=None, doc_type=None,
           date_from=None, date_to=None, top_k=None) -> dict:
    store = get_store()
    where = store.build_where(language=language, doc_type=doc_type,
                              date_from=date_from, date_to=date_to)
    q_emb = get_embedder().encode([query])[0]
    hits = store.query(q_emb, where=where, top_k=top_k)
    result = generate_answer(query, hits)
    return {
        "query": query,
        "filters": {"language": language, "doc_type": doc_type,
                    "date_from": date_from, "date_to": date_to},
        "answer": result["answer"],
        "llm_backend": result["backend"],
        "sources": [
            {"filename": h["metadata"].get("filename"),
             "page": h["metadata"].get("page"),
             "language": h["metadata"].get("language"),
             "doc_type": h["metadata"].get("doc_type"),
             "similarity": h["similarity"],
             "snippet": h["text"][:240]}
            for h in hits
        ],
    }
