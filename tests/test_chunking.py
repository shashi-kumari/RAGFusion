from app.ingestion.text_chunker import TextChunker


def test_chunking_recursive_and_overlap() -> None:
    chunker = TextChunker(chunk_size=30, chunk_overlap=5)
    text = "Section one about policy.\n\nSection two about benefits and leave."

    chunks = chunker.chunk_page(document="sample.txt", page=1, text=text, start_chunk_id=1)

    assert len(chunks) >= 2
    assert all(len(chunk.text) <= 35 for chunk in chunks)
    assert chunks[1].char_start <= chunks[0].char_end
