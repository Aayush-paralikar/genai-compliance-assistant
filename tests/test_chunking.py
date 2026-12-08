"""Tests for page-aware overlapping text chunking."""

from __future__ import annotations

import pytest

from src.pdf_processor import process_pdf_bytes
from src.text_chunker import chunk_document
from tests.conftest import make_pdf_bytes


def test_chunk_creation_preserves_metadata_and_overlap() -> None:
    long_page = " ".join(f"policyword{i}" for i in range(180))
    pdf_bytes = make_pdf_bytes([long_page, "Second page short clause about backups."])
    doc = process_pdf_bytes(pdf_bytes, "chunk_test.pdf")

    chunks = chunk_document(doc, chunk_size=300, chunk_overlap=70)
    page1_chunks = [c for c in chunks if c.page_number == 1]
    page2_chunks = [c for c in chunks if c.page_number == 2]

    assert len(page1_chunks) >= 3
    assert len(page2_chunks) == 1
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.source_filename == "chunk_test.pdf" for c in chunks)

    # Verify consecutive chunks on page 1 actually overlap in character offsets or text.
    first_tail = page1_chunks[0].text[-40:]
    assert any(word in page1_chunks[1].text for word in first_tail.split() if len(word) > 4)


def test_chunker_rejects_invalid_overlap() -> None:
    pdf_bytes = make_pdf_bytes(["Sample policy sentence."])
    doc = process_pdf_bytes(pdf_bytes, "invalid_overlap.pdf")

    with pytest.raises(ValueError, match="strictly smaller"):
        chunk_document(doc, chunk_size=200, chunk_overlap=200)

    with pytest.raises(ValueError, match="cannot be negative"):
        chunk_document(doc, chunk_size=200, chunk_overlap=-10)


def test_chunker_skips_empty_pages() -> None:
    pdf_bytes = make_pdf_bytes(["", "Only page two has text."])
    doc = process_pdf_bytes(pdf_bytes, "sparse.pdf")
    chunks = chunk_document(doc, chunk_size=500, chunk_overlap=100)
    assert len(chunks) == 1
    assert chunks[0].page_number == 2
