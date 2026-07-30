from app.retrieval.bm25_index import BM25Index


def test_bm25_retrieval(sample_chunks) -> None:
    index = BM25Index()
    index.build(sample_chunks)

    results = index.search("leave policy", top_k=2)

    assert len(results) == 2
    assert results[0].chunk.document == "Employee_Handbook.pdf"
