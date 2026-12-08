"""Tests for citation verification and rejection of hallucinated references."""

from __future__ import annotations

from src.citation_manager import validate_citations
from src.schemas import RetrievedChunk, TextChunk


def _make_retrieved() -> list[RetrievedChunk]:
    c1 = TextChunk(
        chunk_id="doc_abc_p002_c001",
        document_id="doc_abc",
        source_filename="policy.pdf",
        page_number=2,
        chunk_index_on_page=1,
        char_start=0,
        char_end=120,
        text="Passwords must be at least 12 characters long and rotated every 90 days for admins.",
    )
    return [RetrievedChunk(chunk=c1, similarity_score=0.72, rank=1)]


def test_valid_citations_pass_and_preserve_true_page() -> None:
    retrieved = _make_retrieved()
    result = validate_citations(
        cited_chunk_ids=["doc_abc_p002_c001"],
        cited_pages=[2],
        supporting_excerpts=["Passwords must be at least 12 characters long"],
        retrieved_chunks=retrieved,
    )
    assert len(result.validated_references) == 1
    assert result.validated_references[0].page_number == 2
    assert result.validated_references[0].source_filename == "policy.pdf"
    assert len(result.verified_excerpts) == 1
    assert result.rejected_citations == []


def test_fabricated_chunk_id_and_page_number_are_rejected() -> None:
    retrieved = _make_retrieved()
    result = validate_citations(
        cited_chunk_ids=["doc_abc_p002_c001", "doc_fake_p099_c001"],
        cited_pages=[2, 99],
        supporting_excerpts=["Completely invented policy quote not present in source."],
        retrieved_chunks=retrieved,
    )
    assert len(result.validated_references) == 1
    assert len(result.rejected_citations) == 3
    assert any("doc_fake_p099_c001" in msg for msg in result.rejected_citations)
    assert any("p.99" in msg for msg in result.rejected_citations)
    assert result.verified_excerpts == []
