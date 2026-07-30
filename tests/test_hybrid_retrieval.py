from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.vector_store import FaissVectorStore


def test_hybrid_retrieval_combines_scores(sample_chunks) -> None:
    from tests.conftest import FakeEmbeddingProvider

    embedder = FakeEmbeddingProvider()
    bm25 = BM25Index()
    bm25.build(sample_chunks)

    vectors = embedder.embed([chunk.text for chunk in sample_chunks])
    store = FaissVectorStore(embedding_dimension=vectors.shape[1])
    store.add(vectors, sample_chunks)

    retriever = HybridRetriever(bm25, store, embedder, bm25_weight=0.6, vector_weight=0.4)
    results = retriever.search("leave policy", top_k=2)

    assert len(results) == 2
    assert results[0].chunk.document == "Employee_Handbook.pdf"
