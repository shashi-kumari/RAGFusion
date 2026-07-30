from sentence_transformers import CrossEncoder

from app.models.domain import RetrievedChunk
from app.retrieval.interfaces import RerankerProvider


class CrossEncoderReranker:
    def __init__(self, model_name: str, model: RerankerProvider | None = None) -> None:
        self._model = model or CrossEncoder(model_name)

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        if not chunks:
            return []

        pairs = [(query, item.chunk.text) for item in chunks]
        scores = self._model.predict(pairs)

        reranked: list[RetrievedChunk] = []
        for item, score in zip(chunks, scores, strict=False):
            item.rerank_score = float(score)
            item.score = float(score)
            reranked.append(item)

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]
