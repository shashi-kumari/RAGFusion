import numpy as np
import pytest

from app.models.domain import DocumentChunk, RetrievedChunk


class FakeEmbeddingProvider:
    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lower = text.lower()
            rows.append(
                [
                    float(lower.count("policy") + lower.count("handbook")),
                    float(lower.count("benefits") + lower.count("leave")),
                    float(len(lower.split())),
                ]
            )
        matrix = np.array(rows, dtype="float32")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return matrix / norms


class FakeCrossEncoder:
    def predict(self, sentence_pairs: list[tuple[str, str]]) -> list[float]:
        query = sentence_pairs[0][0].lower() if sentence_pairs else ""
        scores: list[float] = []
        for _, document in sentence_pairs:
            score = sum(1.0 for token in query.split() if token in document.lower())
            scores.append(score)
        return scores


@pytest.fixture
def sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(1, "Employee_Handbook.pdf", 12, "Leave policy and PTO guidelines", 0, 33),
        DocumentChunk(2, "Travel_Policy.txt", 1, "Expense reimbursement policy", 0, 29),
        DocumentChunk(3, "Benefits.docx", 1, "Medical benefits and insurance enrollment", 0, 41),
    ]


@pytest.fixture
def retrieved_chunks(sample_chunks: list[DocumentChunk]) -> list[RetrievedChunk]:
    return [RetrievedChunk(chunk=chunk, score=float(index)) for index, chunk in enumerate(sample_chunks, start=1)]
