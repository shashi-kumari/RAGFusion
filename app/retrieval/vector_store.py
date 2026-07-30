import json
from pathlib import Path

import faiss
import numpy as np

from app.models.domain import DocumentChunk, RetrievedChunk


class VectorStoreError(Exception):
    """Raised for vector store errors."""


class FaissVectorStore:
    def __init__(self, embedding_dimension: int | None = None) -> None:
        self._embedding_dimension = embedding_dimension
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[DocumentChunk] = []

    @property
    def chunks(self) -> list[DocumentChunk]:
        return self._chunks

    def add(self, embeddings: np.ndarray, chunks: list[DocumentChunk]) -> None:
        if len(chunks) == 0:
            return
        if embeddings.shape[0] != len(chunks):
            raise VectorStoreError("Embeddings and chunk count mismatch")

        dim = int(embeddings.shape[1])
        if self._embedding_dimension is None:
            self._embedding_dimension = dim
        if self._embedding_dimension != dim:
            raise VectorStoreError("Embedding dimension mismatch")

        if self._index is None:
            self._index = faiss.IndexFlatIP(dim)

        self._index.add(embeddings)
        self._chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[RetrievedChunk]:
        if self._index is None or not self._chunks:
            return []

        query = np.asarray(query_embedding, dtype="float32")
        if query.ndim == 1:
            query = query.reshape(1, -1)

        scores, indices = self._index.search(query, top_k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            results.append(RetrievedChunk(chunk=self._chunks[idx], score=float(score), vector_score=float(score)))
        return results

    def save(self, directory: Path) -> None:
        if self._index is None:
            raise VectorStoreError("Index not built")

        directory.mkdir(parents=True, exist_ok=True)
        index_path = directory / "faiss.index"
        metadata_path = directory / "metadata.json"

        faiss.write_index(self._index, str(index_path))
        metadata_path.write_text(
            json.dumps([chunk.__dict__ for chunk in self._chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self, directory: Path) -> None:
        index_path = directory / "faiss.index"
        metadata_path = directory / "metadata.json"
        if not index_path.exists() or not metadata_path.exists():
            raise VectorStoreError("Vector store files missing")

        self._index = faiss.read_index(str(index_path))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self._chunks = [DocumentChunk(**item) for item in metadata]
        self._embedding_dimension = self._index.d
