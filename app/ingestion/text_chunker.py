from dataclasses import dataclass

from app.models.domain import DocumentChunk


@dataclass(slots=True)
class TextChunker:
    chunk_size: int = 600
    chunk_overlap: int = 100
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ")

    def chunk_page(self, *, document: str, page: int, text: str, start_chunk_id: int) -> list[DocumentChunk]:
        clean_text = text.strip()
        if not clean_text:
            return []

        base_parts = self._recursive_split(clean_text)
        chunks: list[DocumentChunk] = []

        cursor = 0
        next_chunk_id = start_chunk_id
        previous_end = 0
        for part in base_parts:
            start = clean_text.find(part, cursor)
            if start < 0:
                start = cursor
            end = start + len(part)
            overlap_start = max(previous_end - self.chunk_overlap, 0) if chunks else start
            overlapped_text = clean_text[overlap_start:end].strip()

            if overlapped_text:
                chunks.append(
                    DocumentChunk(
                        chunk_id=next_chunk_id,
                        document=document,
                        page=page,
                        text=overlapped_text,
                        char_start=overlap_start,
                        char_end=end,
                    )
                )
                next_chunk_id += 1
                previous_end = end
            cursor = end

        return chunks

    def _recursive_split(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        for separator in self.separators:
            split_index = text.rfind(separator, 0, self.chunk_size)
            if split_index > 0:
                left = text[: split_index + len(separator)].strip()
                right = text[split_index + len(separator) :].strip()
                if left and right:
                    return self._recursive_split(left) + self._recursive_split(right)

        left = text[: self.chunk_size].strip()
        right = text[self.chunk_size :].strip()
        if not right:
            return [left]
        return self._recursive_split(left) + self._recursive_split(right)
