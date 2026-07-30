from typing import Protocol

from app.citation.citation_manager import CitationManager
from app.models.domain import RetrievedChunk


class LLMProvider(Protocol):
    def generate(self, prompt: str) -> str:
        ...


class GroundedFallbackLLMProvider:
    def generate(self, prompt: str) -> str:
        return "Based on the retrieved passages, here is the grounded answer:\n" + prompt.split("Context:\n", maxsplit=1)[-1][:400]


class LLMService:
    def __init__(self, provider: LLMProvider, citation_manager: CitationManager) -> None:
        self._provider = provider
        self._citation_manager = citation_manager

    def build_prompt(self, query: str, passages: list[RetrievedChunk]) -> str:
        context_blocks: list[str] = []
        for item in passages:
            citation = self._citation_manager.format_inline(item.chunk.document, item.chunk.page)
            context_blocks.append(f"{item.chunk.text}\nCitation: {citation}")
        context = "\n\n".join(context_blocks)
        return (
            "You are a grounded enterprise assistant. "
            "Answer only from provided context and keep citations.\n"
            f"Question: {query}\n"
            f"Context:\n{context}"
        )

    def generate_answer(self, query: str, passages: list[RetrievedChunk]) -> str:
        prompt = self.build_prompt(query, passages)
        answer = self._provider.generate(prompt)
        citation_suffix = " ".join(
            self._citation_manager.format_inline(item.chunk.document, item.chunk.page) for item in passages[:3]
        )
        return f"{answer}\n\nSources: {citation_suffix}".strip()
