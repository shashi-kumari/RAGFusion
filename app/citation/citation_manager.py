from app.models.domain import RetrievedChunk
from app.models.schemas import CitationOut


class CitationManager:
    def build_citations(self, chunks: list[RetrievedChunk]) -> list[CitationOut]:
        seen: set[tuple[str, int, int]] = set()
        citations: list[CitationOut] = []
        for item in chunks:
            key = (item.chunk.document, item.chunk.page, item.chunk.chunk_id)
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                CitationOut(
                    document=item.chunk.document,
                    page=item.chunk.page,
                    chunk=item.chunk.chunk_id,
                )
            )
        return citations

    @staticmethod
    def format_inline(document: str, page: int) -> str:
        return f"[{document}, p.{page}]"
