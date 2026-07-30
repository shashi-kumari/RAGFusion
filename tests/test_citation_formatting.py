from app.citation.citation_manager import CitationManager


def test_citation_formatting_and_build(retrieved_chunks) -> None:
    manager = CitationManager()

    inline = manager.format_inline("Employee_Handbook.pdf", 12)
    citations = manager.build_citations(retrieved_chunks)

    assert inline == "[Employee_Handbook.pdf, p.12]"
    assert citations[0].document == "Employee_Handbook.pdf"
    assert citations[0].page == 12
