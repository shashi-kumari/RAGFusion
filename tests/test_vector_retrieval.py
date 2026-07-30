from app.retrieval.vector_store import FaissVectorStore


def test_vector_retrieval(sample_chunks) -> None:
    from tests.conftest import FakeEmbeddingProvider

    embedder = FakeEmbeddingProvider()
    vectors = embedder.embed([chunk.text for chunk in sample_chunks])

    store = FaissVectorStore(embedding_dimension=vectors.shape[1])
    store.add(vectors, sample_chunks)

    query_embedding = embedder.embed(["policy benefits"])[0]
    results = store.search(query_embedding, top_k=2)

    assert len(results) == 2
    assert results[0].score >= results[1].score
