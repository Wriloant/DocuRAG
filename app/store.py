"""
Storage layer = two complementary stores:

  * SQLite ``documents`` table  -> one row per uploaded file holding the
    structured, document-level metadata and the full extracted text. This is the
    system of record for listing / auditing and for the manual filter values.
  * Chroma ``doc_chunks`` collection -> one record per text chunk: the vector,
    the chunk text, and a copy of the filterable metadata.

Hybrid search happens inside Chroma: a ``where`` clause pre-filters candidates by
metadata (language / type / date range) and the HNSW index then ranks the
survivors by cosine similarity to the query vector. Pre-filtering first means
similarity is only ever computed over documents the user actually allowed,
so a strict filter can never be "out-voted" by a semantically closer but
disallowed chunk.

Schema (Chroma chunk metadata)
------------------------------
  doc_id      str    parent document id (FK to SQLite)
  filename    str
  doc_type    str    e.g. invoice | notice | report   (user-supplied)
  doc_date    int    YYYYMMDD  (int -> supports $gte/$lte range filters)
  language    str    bn | en | mixed   (auto-detected)
  page        int
  chunk_index int
"""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import chromadb

from .config import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    doc_type    TEXT,
    doc_date    INTEGER,                 -- YYYYMMDD
    language    TEXT,
    num_pages   INTEGER,
    num_chunks  INTEGER,
    char_count  INTEGER,
    created_at  TEXT,
    full_text   TEXT
);
"""


class Store:
    def __init__(self):
        self.db = sqlite3.connect(settings.sqlite_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute(_SCHEMA)
        self.db.commit()

        self.chroma = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self.col = self.chroma.get_or_create_collection(
            settings.collection_name, metadata={"hnsw:space": "cosine"}
        )

    # ---- write ------------------------------------------------------------
    def add_document(self, *, filename, doc_type, doc_date, language,
                     num_pages, full_text, chunks, embeddings,
                     chunk_meta) -> str:
        doc_id = uuid.uuid4().hex
        self.db.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)",
            (doc_id, filename, doc_type, doc_date, language, num_pages,
             len(chunks), len(full_text),
             datetime.now(timezone.utc).isoformat(), full_text),
        )
        self.db.commit()

        ids, metas = [], []
        for i, m in enumerate(chunk_meta):
            ids.append(f"{doc_id}:{i}")
            meta = {"doc_id": doc_id, "filename": filename,
                    "doc_type": doc_type or "unknown",
                    "language": m.get("language", language),
                    "page": m["page"], "chunk_index": i}
            if doc_date is not None:
                meta["doc_date"] = doc_date
            metas.append(meta)
        self.col.add(ids=ids, documents=chunks,
                     embeddings=[e.tolist() for e in embeddings], metadatas=metas)
        return doc_id

    # ---- hybrid query -----------------------------------------------------
    @staticmethod
    def build_where(*, language=None, doc_type=None,
                    date_from=None, date_to=None) -> Optional[dict]:
        """Translate manual filters into a Chroma ``where`` clause."""
        clauses = []
        if language:
            clauses.append({"language": {"$eq": language}})
        if doc_type:
            clauses.append({"doc_type": {"$eq": doc_type}})
        if date_from is not None:
            clauses.append({"doc_date": {"$gte": int(date_from)}})
        if date_to is not None:
            clauses.append({"doc_date": {"$lte": int(date_to)}})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def query(self, query_embedding, where=None, top_k=None):
        top_k = top_k or settings.top_k
        res = self.col.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k, where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, dist in zip(res["documents"][0],
                                   res["metadatas"][0], res["distances"][0]):
            hits.append({"text": doc, "metadata": meta,
                         "similarity": round(1.0 - dist, 4)})
        return hits

    # ---- read -------------------------------------------------------------
    def list_documents(self):
        rows = self.db.execute(
            "SELECT id,filename,doc_type,doc_date,language,num_pages,"
            "num_chunks,char_count,created_at FROM documents "
            "ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def stats(self):
        n_docs = self.db.execute("SELECT COUNT(*) c FROM documents").fetchone()["c"]
        return {"documents": n_docs, "chunks": self.col.count(),
                "languages": [r["language"] for r in self.db.execute(
                    "SELECT DISTINCT language FROM documents").fetchall()]}


_STORE = None


def get_store() -> Store:
    global _STORE
    if _STORE is None:
        _STORE = Store()
    return _STORE
