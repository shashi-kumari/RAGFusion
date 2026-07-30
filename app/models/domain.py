from dataclasses import dataclass


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: int
    document: str
    page: int
    text: str
    char_start: int
    char_end: int


@dataclass(slots=True)
class RetrievedChunk:
    chunk: DocumentChunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rerank_score: float = 0.0
