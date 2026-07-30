from typing import Protocol

import numpy as np


class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        ...


class RerankerProvider(Protocol):
    def predict(self, sentence_pairs: list[tuple[str, str]]) -> list[float]:
        ...
