from app.reranking.cross_encoder_reranker import CrossEncoderReranker


def test_cross_encoder_reranker_orders_results(retrieved_chunks) -> None:
    from tests.conftest import FakeCrossEncoder

    reranker = CrossEncoderReranker(model_name="fake", model=FakeCrossEncoder())
    results = reranker.rerank("leave policy", retrieved_chunks, top_k=2)

    assert len(results) == 2
    assert results[0].chunk.document == "Employee_Handbook.pdf"
