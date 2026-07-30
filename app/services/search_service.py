from pathlib import Path

from loguru import logger

from app.citation.citation_manager import CitationManager
from app.ingestion.document_loader import DocumentLoader
from app.ingestion.text_chunker import TextChunker
from app.llm.service import GroundedFallbackLLMProvider, LLMService
from app.models.domain import DocumentChunk
from app.models.schemas import RetrievedChunkOut, SearchResponse
from app.reranking.cross_encoder_reranker import CrossEncoderReranker
from app.retrieval.bm25_index import BM25Index
from app.retrieval.embedding_generator import SentenceTransformerEmbeddingGenerator
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.vector_store import FaissVectorStore


class SearchService:
    def __init__(
        self,
        document_loader: DocumentLoader,
        text_chunker: TextChunker,
        embedder: SentenceTransformerEmbeddingGenerator,
        vector_store: FaissVectorStore,
        bm25_index: BM25Index,
        hybrid_retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        llm_service: LLMService,
        citation_manager: CitationManager,
    ) -> None:
        self._document_loader = document_loader
        self._text_chunker = text_chunker
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._hybrid_retriever = hybrid_retriever
        self._reranker = reranker
        self._llm_service = llm_service
        self._citation_manager = citation_manager

    def index_documents(self, documents_dir: Path, vector_store_dir: Path) -> dict[str, int]:
        loaded_documents = self._document_loader.load_directory(documents_dir)
        chunks: list[DocumentChunk] = []
        chunk_id = 1

        for filename, pages in loaded_documents.items():
            for page_number, text in pages:
                page_chunks = self._text_chunker.chunk_page(
                    document=filename,
                    page=page_number,
                    text=text,
                    start_chunk_id=chunk_id,
                )
                chunks.extend(page_chunks)
                chunk_id += len(page_chunks)

        if not chunks:
            logger.warning("No chunks created during indexing")
            return {"documents": len(loaded_documents), "chunks": 0}

        embeddings = self._embedder.embed([chunk.text for chunk in chunks])
        self._vector_store.add(embeddings, chunks)
        self._vector_store.save(vector_store_dir)

        self._bm25_index.build(chunks)
        self._bm25_index.save(vector_store_dir / "bm25.pkl")

        logger.info("Indexed {} documents and {} chunks", len(loaded_documents), len(chunks))
        return {"documents": len(loaded_documents), "chunks": len(chunks)}

    def search(self, query: str, top_k: int) -> SearchResponse:
        hybrid_results = self._hybrid_retriever.search(query=query, top_k=top_k)
        reranked = self._reranker.rerank(query=query, chunks=hybrid_results, top_k=top_k)

        answer = self._llm_service.generate_answer(query, reranked)
        citations = self._citation_manager.build_citations(reranked)

        retrieved_chunks = [
            RetrievedChunkOut(
                chunk_id=item.chunk.chunk_id,
                document=item.chunk.document,
                page=item.chunk.page,
                text=item.chunk.text,
                score=item.score,
                char_start=item.chunk.char_start,
                char_end=item.chunk.char_end,
            )
            for item in reranked
        ]

        return SearchResponse(
            query=query,
            answer=answer,
            citations=citations,
            retrieved_chunks=retrieved_chunks,
        )


def build_search_service(
    *,
    embedding_model_name: str,
    reranker_model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    bm25_weight: float,
    vector_weight: float,
) -> SearchService:
    loader = DocumentLoader()
    chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embedder = SentenceTransformerEmbeddingGenerator(embedding_model_name)
    vector_store = FaissVectorStore()
    bm25_index = BM25Index()
    hybrid = HybridRetriever(
        bm25_index=bm25_index,
        vector_store=vector_store,
        embedding_provider=embedder,
        bm25_weight=bm25_weight,
        vector_weight=vector_weight,
    )
    reranker = CrossEncoderReranker(reranker_model_name)
    citation_manager = CitationManager()
    llm_service = LLMService(provider=GroundedFallbackLLMProvider(), citation_manager=citation_manager)

    return SearchService(
        document_loader=loader,
        text_chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
        hybrid_retriever=hybrid,
        reranker=reranker,
        llm_service=llm_service,
        citation_manager=citation_manager,
    )
