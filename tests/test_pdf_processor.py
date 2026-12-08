"""Tests for PDF validation, text extraction, page preservation, and scanned PDF detection."""

from __future__ import annotations

import pytest

from src.config import AppConfig
from src.pdf_processor import PDFProcessingError, clean_extracted_text, process_pdf_bytes
from tests.conftest import make_pdf_bytes


def test_valid_pdf_extraction_preserves_pages(synthetic_policy_pdf_bytes: bytes) -> None:
    doc = process_pdf_bytes(synthetic_policy_pdf_bytes, "policy.pdf")
    assert doc.filename == "policy.pdf"
    assert doc.page_count == 3
    assert doc.pages_with_text == 3
    assert doc.empty_page_numbers == []
    assert [p.page_number for p in doc.pages] == [1, 2, 3]
    assert "least-privilege RBAC" in doc.pages[0].text
    assert "12 characters" in doc.pages[1].text
    assert "seven (7) years" in doc.pages[2].text
    assert doc.is_scanned_warning is False


def test_reject_non_pdf_extension() -> None:
    with pytest.raises(PDFProcessingError, match="Unsupported file format"):
        process_pdf_bytes(b"%PDF-1.4 fake", "policy.txt")


def test_reject_invalid_pdf_signature() -> None:
    with pytest.raises(PDFProcessingError, match="Invalid PDF file signature"):
        process_pdf_bytes(b"NOT A REAL PDF FILE", "fake.pdf")


def test_reject_corrupted_pdf() -> None:
    with pytest.raises(PDFProcessingError, match="corrupted or malformed"):
        process_pdf_bytes(b"%PDF-1.7\n%%%corrupted_binary_content", "broken.pdf")


def test_reject_password_protected_pdf() -> None:
    encrypted_bytes = make_pdf_bytes(["Secret policy text"], encrypt_password="secret123")
    with pytest.raises(PDFProcessingError, match="password-protected"):
        process_pdf_bytes(encrypted_bytes, "locked.pdf")


def test_reject_oversized_pdf() -> None:
    tiny_config = AppConfig(
        gemini_api_key=None,
        gemini_model="gemini-4-hydrogen",
        gemini_model_from_env=False,
        gemini_model_is_placeholder=False,
        max_upload_mb=1,
    )
    oversized = b"%PDF-1.4\n" + (b"0" * (tiny_config.max_upload_bytes + 100))
    with pytest.raises(PDFProcessingError, match="exceeds the configured 1 MB"):
        process_pdf_bytes(oversized, "large.pdf", config=tiny_config)


def test_reject_exceeding_max_pages() -> None:
    pdf_bytes = make_pdf_bytes(["Page 1", "Page 2", "Page 3"])
    strict_cfg = AppConfig(
        gemini_api_key=None,
        gemini_model="gemini-4-hydrogen",
        gemini_model_from_env=False,
        gemini_model_is_placeholder=False,
        max_pages=2,
    )
    with pytest.raises(PDFProcessingError, match="exceeds the configured maximum limit of 2 pages"):
        process_pdf_bytes(pdf_bytes, "too_many_pages.pdf", config=strict_cfg)


def test_empty_text_scanned_pdf_warning() -> None:
    empty_pages_pdf = make_pdf_bytes(["", ""])
    doc = process_pdf_bytes(empty_pages_pdf, "scanned.pdf")
    assert doc.page_count == 2
    assert doc.pages_with_text == 0
    assert doc.empty_page_numbers == [1, 2]
    assert doc.is_scanned_warning is True
    assert any("OCR" in w for w in doc.warnings)


def test_clean_extracted_text_normalizes_whitespace() -> None:
    raw = "Line   one\t\twith spaces\r\n\r\n\r\n\r\nLine\u00a0two\u200b"
    cleaned = clean_extracted_text(raw)
    assert cleaned == "Line one with spaces\n\nLine two"
