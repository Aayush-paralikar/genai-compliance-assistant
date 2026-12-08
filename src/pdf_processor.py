"""PDF validation and page-aware text extraction using PyMuPDF.

All document processing happens locally in memory. Uploaded PDFs are not
persisted to disk by default.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import List, Optional

import pymupdf  # PyMuPDF

from src.config import AppConfig, load_config
from src.schemas import PageText, ProcessedDocument


class PDFProcessingError(Exception):
    """Raised when an uploaded file fails validation or cannot be processed safely."""


_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks and section structure."""
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = _ZERO_WIDTH_RE.sub("", text)

    cleaned_lines: List[str] = []
    for line in text.split("\n"):
        collapsed = _MULTI_SPACE_RE.sub(" ", line).strip()
        cleaned_lines.append(collapsed)

    joined = "\n".join(cleaned_lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def validate_pdf_bytes(
    pdf_bytes: bytes,
    filename: str,
    config: Optional[AppConfig] = None,
) -> None:
    """Validate filename extension, size limit, and PDF magic header."""
    cfg = config or load_config()

    if not filename or not filename.strip():
        raise PDFProcessingError("Missing filename. Please upload a valid .pdf file.")

    if not filename.lower().strip().endswith(".pdf"):
        raise PDFProcessingError(
            f"Unsupported file format for '{filename}'. Only PDF (.pdf) documents are supported."
        )

    if not pdf_bytes:
        raise PDFProcessingError("The uploaded file is empty (0 bytes).")

    if len(pdf_bytes) > cfg.max_upload_bytes:
        size_mb = len(pdf_bytes) / (1024 * 1024)
        raise PDFProcessingError(
            f"File size ({size_mb:.2f} MB) exceeds the configured {cfg.max_upload_mb} MB upload limit."
        )

    header_window = pdf_bytes[:1024]
    if b"%PDF-" not in header_window:
        raise PDFProcessingError(
            f"Invalid PDF file signature for '{filename}'. The file does not appear to be a genuine PDF document."
        )


def process_pdf_bytes(
    pdf_bytes: bytes,
    filename: str,
    config: Optional[AppConfig] = None,
) -> ProcessedDocument:
    """Extract and clean text page by page from an in-memory PDF document.

    Preserves 1-based original page numbers and flags pages without extractable
    text so users are alerted when a scanned PDF may require OCR.
    """
    cfg = config or load_config()
    validate_pdf_bytes(pdf_bytes, filename, cfg)

    doc: Optional[pymupdf.Document] = None
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFProcessingError(
            f"Unable to open '{filename}'. The PDF appears corrupted or malformed."
        ) from exc

    try:
        if doc.is_encrypted or getattr(doc, "needs_pass", False):
            raise PDFProcessingError(
                f"'{filename}' is password-protected or encrypted. "
                "Please remove the PDF password before uploading."
            )

        page_count = doc.page_count
        if page_count <= 0:
            raise PDFProcessingError(f"'{filename}' contains zero pages.")

        if page_count > cfg.max_pages:
            raise PDFProcessingError(
                f"'{filename}' has {page_count} pages, which exceeds the configured maximum "
                f"limit of {cfg.max_pages} pages."
            )

        pages: List[PageText] = []
        empty_page_numbers: List[int] = []
        pages_with_images_no_text = 0

        for idx in range(page_count):
            page_number = idx + 1
            page = doc.load_page(idx)
            raw_text = page.get_text("text") or ""
            cleaned = clean_extracted_text(raw_text)
            char_count = len(cleaned)
            word_count = len(cleaned.split()) if cleaned else 0
            has_text = char_count > 0

            try:
                image_count = len(page.get_images(full=False))
            except Exception:
                image_count = 0

            ocr_warning = (not has_text) or (char_count < 25 and image_count > 0)
            if not has_text:
                empty_page_numbers.append(page_number)
            if ocr_warning and image_count > 0 and char_count < 25:
                pages_with_images_no_text += 1

            pages.append(
                PageText(
                    page_number=page_number,
                    text=cleaned,
                    char_count=char_count,
                    word_count=word_count,
                    has_extractable_text=has_text,
                    image_count=image_count,
                    ocr_warning=ocr_warning,
                )
            )

        pages_with_text = sum(1 for p in pages if p.has_extractable_text)
        total_characters = sum(p.char_count for p in pages)
        total_words = sum(p.word_count for p in pages)

        warnings: List[str] = []
        is_scanned_warning = False

        if pages_with_text == 0:
            is_scanned_warning = True
            warnings.append(
                "No extractable text was found on any page. This document appears to be an "
                "image-only or scanned PDF. OCR (Optical Character Recognition) is not included "
                "in v1; please run OCR before uploading for AI analysis."
            )
        elif empty_page_numbers:
            ratio_empty = len(empty_page_numbers) / page_count
            if ratio_empty >= 0.4 or pages_with_images_no_text > 0:
                is_scanned_warning = True
            page_list_str = ", ".join(str(p) for p in empty_page_numbers[:15])
            suffix = "..." if len(empty_page_numbers) > 15 else ""
            warnings.append(
                f"{len(empty_page_numbers)} of {page_count} page(s) contain no extractable text "
                f"(pages: {page_list_str}{suffix}). Image-only or scanned pages require OCR before analysis."
            )

        doc_hash = hashlib.sha256(pdf_bytes).hexdigest()[:16]

        return ProcessedDocument(
            document_id=f"doc_{doc_hash}",
            filename=filename.strip(),
            file_size_bytes=len(pdf_bytes),
            page_count=page_count,
            pages_with_text=pages_with_text,
            empty_page_numbers=empty_page_numbers,
            total_characters=total_characters,
            total_words=total_words,
            is_scanned_warning=is_scanned_warning,
            warnings=warnings,
            pages=pages,
        )
    finally:
        doc.close()
