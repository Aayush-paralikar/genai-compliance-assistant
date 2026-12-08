"""Tests for TF-IDF indexing and cosine similarity retrieval."""

from __future__ import annotations

from src.document_retriever import DocumentRetriever, format_no_evidence_message
from src.schemas import TextChunk


def test_relevant_document_retrieval_ranks_matching_page_first(
    sample_chunks_and_retriever: tuple[list[TextChunk], DocumentRetriever],
) -> None:
    _, retriever = sample_chunks_and_retriever
    assert retriever.is_ready

    results = retriever.retrieve("financial records data retention years", top_k=2, min_similarity=0.05)
    assert len(results) >= 1
    assert results[0].chunk.page_number == 3
    assert results[0].similarity_score > 0.1


def test_no_relevant_content_returns_empty_and_clear_message(
    sample_chunks_and_retriever: tuple[list[TextChunk], DocumentRetriever],
) -> None:
    _, retriever = sample_chunks_and_retriever
    results = retriever.retrieve("cryptocurrency brokerage personal trading", top_k=4, min_similarity=0.05)
    assert results == []
    msg = format_no_evidence_message("cryptocurrency brokerage")
    assert "No sufficiently relevant document excerpts" in msg


def test_empty_retriever_handles_queries_safely() -> None:
    retriever = DocumentRetriever([])
    assert retriever.is_ready is False
    assert retriever.retrieve("password length") == []
    assert retriever.get_representative_chunks() == []
