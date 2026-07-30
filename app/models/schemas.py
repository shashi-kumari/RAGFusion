from typing import Any

from pydantic import BaseModel, Field


class CitationOut(BaseModel):
    document: str
    page: int
    chunk: int


class RetrievedChunkOut(BaseModel):
    chunk_id: int
    document: str
    page: int
    text: str
    score: float
    char_start: int
    char_end: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)


class SearchResponse(BaseModel):
    query: str
    answer: str
    citations: list[CitationOut]
    retrieved_chunks: list[RetrievedChunkOut]


class UploadResponse(BaseModel):
    filename: str
    saved_to: str


class IndexResponse(BaseModel):
    indexed_documents: int
    indexed_chunks: int
    details: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    app: str
