from pathlib import Path

import fitz
from docx import Document as DocxDocument


class DocumentLoaderError(Exception):
    """Raised when document loading fails."""


class DocumentLoader:
    supported_suffixes = {".pdf", ".docx", ".txt"}

    def load_file(self, file_path: Path) -> list[tuple[int, str]]:
        suffix = file_path.suffix.lower()
        if suffix not in self.supported_suffixes:
            raise DocumentLoaderError(f"Unsupported file type: {suffix}")
        if suffix == ".pdf":
            return self._load_pdf(file_path)
        if suffix == ".docx":
            return self._load_docx(file_path)
        return self._load_txt(file_path)

    def load_directory(self, directory: Path) -> dict[str, list[tuple[int, str]]]:
        results: dict[str, list[tuple[int, str]]] = {}
        for file_path in sorted(directory.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_suffixes:
                results[file_path.name] = self.load_file(file_path)
        return results

    @staticmethod
    def _load_pdf(file_path: Path) -> list[tuple[int, str]]:
        pages: list[tuple[int, str]] = []
        try:
            with fitz.open(file_path) as doc:
                for index, page in enumerate(doc, start=1):
                    pages.append((index, page.get_text("text").strip()))
        except Exception as exc:
            raise DocumentLoaderError(f"Failed to load PDF {file_path}") from exc
        return pages

    @staticmethod
    def _load_docx(file_path: Path) -> list[tuple[int, str]]:
        try:
            document = DocxDocument(file_path)
            paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
            return [(1, "\n".join(paragraphs))]
        except Exception as exc:
            raise DocumentLoaderError(f"Failed to load DOCX {file_path}") from exc

    @staticmethod
    def _load_txt(file_path: Path) -> list[tuple[int, str]]:
        try:
            return [(1, file_path.read_text(encoding="utf-8").strip())]
        except Exception as exc:
            raise DocumentLoaderError(f"Failed to load TXT {file_path}") from exc
