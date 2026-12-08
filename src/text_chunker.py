"""Page-aware text chunking with configurable chunk size and overlap."""

from __future__ import annotations

from typing import List, Optional

from src.config import AppConfig, load_config
from src.schemas import ProcessedDocument, TextChunk


def _find_clean_split(text: str, start: int, target_end: int, min_end: int) -> int:
    """Find a clean natural boundary near target_end without breaking words awkwardly."""
    if target_end >= len(text):
        return len(text)

    window = text[min_end:target_end]
    for separator in ("\n\n", ". ", ".\n", "\n", "; ", " "):
        pos = window.rfind(separator)
        if pos != -1:
            split_idx = min_end + pos + (len(separator) if separator != " " else 0)
            if split_idx > start:
                return split_idx

    return target_end


def chunk_document(
    document: ProcessedDocument,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    config: Optional[AppConfig] = None,
) -> List[TextChunk]:
    """Split extracted document text into overlapping, page-grounded chunks.

    Chunking operates within each page so every chunk preserves an unambiguous
    1-based original PDF page reference and unique chunk identifier.
    """
    cfg = config or load_config()
    size = chunk_size if chunk_size is not None else cfg.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else cfg.chunk_overlap

    if size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if overlap >= size:
        raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")

    chunks: List[TextChunk] = []

    for page in document.pages:
        text = page.text.strip()
        if not text:
            continue

        text_len = len(text)
        start = 0
        chunk_idx = 1

        while start < text_len:
            raw_end = min(start + size, text_len)
            if raw_end < text_len:
                min_boundary = start + max(int(size * 0.65), size - overlap)
                end = _find_clean_split(text, start, raw_end, min_boundary)
            else:
                end = raw_end

            if end <= start:
                end = raw_end

            slice_text = text[start:end].strip()
            if slice_text:
                chunk_id = f"{document.document_id}_p{page.page_number:03d}_c{chunk_idx:03d}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        document_id=document.document_id,
                        source_filename=document.filename,
                        page_number=page.page_number,
                        chunk_index_on_page=chunk_idx,
                        char_start=start,
                        char_end=end,
                        text=slice_text,
                    )
                )
                chunk_idx += 1

            if end >= text_len:
                break

            next_start = max(0, end - overlap)
            if next_start <= start:
                next_start = end
            start = next_start

    return chunks
