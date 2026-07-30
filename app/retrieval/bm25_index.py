import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.models.domain import DocumentChunk, RetrievedChunk


class BM25IndexError(Exception):
    """Raised for BM25 errors."""


class BM25Index:
    def __init__(self) -> None:
        self._tokenized_corpus: list[list[str]] = []
        self._chunks: list[DocumentChunk] = []
        self._bm25: BM25Okapi | None = None

    @property
    def chunks(self) -> list[DocumentChunk]:
        return self._chunks

    def build(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = chunks
        self._tokenized_corpus = [self._tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if self._bm25 is None:
            return []

        query_tokens = self._tokenize(query)
        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        return [
            RetrievedChunk(chunk=self._chunks[idx], score=float(scores[idx]), bm25_score=float(scores[idx]))
            for idx in ranked_indices
        ]

    def save(self, file_path: Path) -> None:
        payload = {"chunks": [chunk.__dict__ for chunk in self._chunks], "corpus": self._tokenized_corpus}
        file_path.write_bytes(pickle.dumps(payload))

    def load(self, file_path: Path) -> None:
        if not file_path.exists():
            raise BM25IndexError("BM25 file missing")
        payload = pickle.loads(file_path.read_bytes())
        self._tokenized_corpus = payload["corpus"]
        self._chunks = [DocumentChunk(**item) for item in payload["chunks"]]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [token for token in text.lower().split() if token]
