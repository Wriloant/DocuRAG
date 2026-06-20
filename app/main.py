"""
FastAPI entrypoint.

Run locally:
    uvicorn app.main:app --reload
Then open http://localhost:8000  (UI)  or  http://localhost:8000/docs (Swagger).
"""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import rag
from .config import settings
from .schemas import IngestResponse, SearchRequest, SearchResponse
from .store import get_store

app = FastAPI(title="Local OCR + Dynamic RAG",
              description="Fully local Bangla/English document RAG with hybrid "
                          "(metadata + semantic) search.",
              version="1.0.0")

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"


@app.get("/", include_in_schema=False)
def home():
    index = STATIC_DIR / "index.html"
    return FileResponse(index) if index.exists() else {"status": "ok"}


@app.get("/api/health")
def health():
    return {"status": "ok", "embed_backend": settings.embed_backend,
            "llm_backend": settings.llm_backend,
            "tesseract_langs": settings.tesseract_langs}


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...),
                 doc_type: str | None = Form(None),
                 doc_date: int | None = Form(None)):
    """Upload a scanned/PDF/image document; OCR + chunk + embed + store it."""
    dest = Path(settings.upload_dir) / file.filename
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        return rag.ingest_file(dest, file.filename, doc_type, doc_date)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/search", response_model=SearchResponse)
def search(req: SearchRequest):
    """Hybrid search: manual metadata filters + semantic query -> grounded answer."""
    return rag.search(req.query, language=req.language, doc_type=req.doc_type,
                      date_from=req.date_from, date_to=req.date_to, top_k=req.top_k)


@app.get("/api/documents")
def documents():
    return get_store().list_documents()


@app.get("/api/stats")
def stats():
    return get_store().stats()


# Serve the rest of /static (css/js) if present.
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
