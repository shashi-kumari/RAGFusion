from app.models.domain import RetrievedChunk
from app.retrieval.bm25_index import BM25Index
from app.retrieval.interfaces import EmbeddingProvider
from app.retrieval.vector_store import FaissVectorStore


class HybridRetriever:
    def __init__(
        self,
        bm25_index: BM25Index,
        vector_store: FaissVectorStore,
        embedding_provider: EmbeddingProvider,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
    ) -> None:
        self._bm25_index = bm25_index
        self._vector_store = vector_store
        self._embedding_provider = embedding_provider
        self._bm25_weight = bm25_weight
        self._vector_weight = vector_weight

    def search(self, query: str, top_k: int = 5, candidate_multiplier: int = 4) -> list[RetrievedChunk]:
        candidate_k = max(top_k * candidate_multiplier, top_k)
        bm25_results = self._bm25_index.search(query, top_k=candidate_k)

        query_embedding = self._embedding_provider.embed([query])
        vector_results = self._vector_store.search(query_embedding[0], top_k=candidate_k)

        bm25_scores = self._normalize_scores({item.chunk.chunk_id: item.score for item in bm25_results})
        vector_scores = self._normalize_scores({item.chunk.chunk_id: item.score for item in vector_results})

        combined: dict[int, RetrievedChunk] = {}

        for item in bm25_results:
            chunk_id = item.chunk.chunk_id
            combined[chunk_id] = RetrievedChunk(
                chunk=item.chunk,
                score=self._bm25_weight * bm25_scores.get(chunk_id, 0.0),
                bm25_score=item.score,
                vector_score=0.0,
            )

        for item in vector_results:
            chunk_id = item.chunk.chunk_id
            weighted_vector = self._vector_weight * vector_scores.get(chunk_id, 0.0)
            if chunk_id not in combined:
                combined[chunk_id] = RetrievedChunk(
                    chunk=item.chunk,
                    score=weighted_vector,
                    bm25_score=0.0,
                    vector_score=item.score,
                )
            else:
                existing = combined[chunk_id]
                existing.score += weighted_vector
                existing.vector_score = item.score

        ranked = sorted(combined.values(), key=lambda item: item.score, reverse=True)
        return ranked[:top_k]

    @staticmethod
    def _normalize_scores(scores: dict[int, float]) -> dict[int, float]:
        if not scores:
            return {}
        min_score = min(scores.values())
        max_score = max(scores.values())
        if max_score == min_score:
            return {key: 1.0 for key in scores}
        return {key: (value - min_score) / (max_score - min_score) for key, value in scores.items()}
