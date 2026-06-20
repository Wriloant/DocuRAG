"""Request / response models for the API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., description="Natural-language question (Bangla or English)")
    language: Optional[str] = Field(None, description="Filter: bn | en | mixed")
    doc_type: Optional[str] = Field(None, description="Filter: e.g. invoice, notice")
    date_from: Optional[int] = Field(None, description="Filter: YYYYMMDD inclusive")
    date_to: Optional[int] = Field(None, description="Filter: YYYYMMDD inclusive")
    top_k: Optional[int] = Field(None, ge=1, le=20)


class Source(BaseModel):
    filename: Optional[str]
    page: Optional[int]
    language: Optional[str]
    doc_type: Optional[str]
    similarity: float
    snippet: str


class SearchResponse(BaseModel):
    query: str
    filters: dict
    answer: str
    llm_backend: str
    sources: list[Source]


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    language: str
    pages: int
    chunks: int
    chars: int
    embedder: str
