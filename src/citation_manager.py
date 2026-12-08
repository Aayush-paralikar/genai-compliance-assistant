"""Citation validation utilities to prevent fabricated page numbers or chunk IDs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence

from src.schemas import RetrievedChunk, SourceReference

_WS_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase for resilient excerpt matching."""
    return _WS_RE.sub(" ", text or "").strip().lower()


def _excerpt_matches_context(excerpt: str, chunk_texts: Sequence[str]) -> bool:
    """Check whether an LLM-quoted excerpt genuinely appears in retrieved chunks."""
    norm_excerpt = _normalize_text(excerpt)
    if len(norm_excerpt) < 12:
        return False

    for raw_text in chunk_texts:
        norm_chunk = _normalize_text(raw_text)
        if norm_excerpt in norm_chunk:
            return True

    # Fallback: check high token overlap in case of minor punctuation normalization.
    excerpt_words = [w for w in norm_excerpt.split(" ") if len(w) > 2]
    if len(excerpt_words) < 4:
        return False
    excerpt_set = set(excerpt_words)
    for raw_text in chunk_texts:
        chunk_words = set(_normalize_text(raw_text).split(" "))
        overlap = len(excerpt_set & chunk_words) / len(excerpt_set)
        if overlap >= 0.8:
            return True
    return False


@dataclass
class CitationValidationResult:
    """Verified references alongside rejected citations and diagnostic warnings."""

    validated_references: List[SourceReference]
    verified_excerpts: List[str]
    rejected_citations: List[str]
    warnings: List[str]


def validate_citations(
    cited_chunk_ids: Sequence[str],
    cited_pages: Sequence[int],
    supporting_excerpts: Sequence[str],
    retrieved_chunks: Sequence[RetrievedChunk],
) -> CitationValidationResult:
    """Validate model-claimed chunk IDs, page numbers, and quoted excerpts against retrieved chunks.

    Never trusts model-supplied page numbers or filenames directly: every accepted
    reference takes its filename and 1-based page number from the actual retrieved chunk.
    """
    valid_by_id: Dict[str, RetrievedChunk] = {
        rc.chunk.chunk_id: rc for rc in retrieved_chunks
    }
    valid_pages = {rc.chunk.page_number for rc in retrieved_chunks}
    chunk_texts = [rc.chunk.text for rc in retrieved_chunks]

    validated_refs: List[SourceReference] = []
    seen_chunk_ids = set()
    rejected: List[str] = []
    warnings: List[str] = []

    for raw_id in cited_chunk_ids:
        cid = (raw_id or "").strip()
        if not cid:
            continue
        if cid in valid_by_id:
            if cid not in seen_chunk_ids:
                rc = valid_by_id[cid]
                excerpt_preview = rc.chunk.text[:260].strip()
                if len(rc.chunk.text) > 260:
                    excerpt_preview += "..."
                validated_refs.append(
                    SourceReference(
                        chunk_id=rc.chunk.chunk_id,
                        source_filename=rc.chunk.source_filename,
                        page_number=rc.chunk.page_number,
                        similarity_score=rc.similarity_score,
                        excerpt=excerpt_preview,
                    )
                )
                seen_chunk_ids.add(cid)
        else:
            rejected.append(f"Unverified chunk ID '{cid}'")

    validated_ref_pages = {ref.page_number for ref in validated_refs}
    for page_num in cited_pages:
        if page_num not in valid_pages:
            rejected.append(f"Invalid page reference p.{page_num} (not in retrieved chunks)")
        elif validated_refs and page_num not in validated_ref_pages:
            warnings.append(
                f"Model listed page p.{page_num} without citing a specific chunk ID from that page."
            )

    verified_excerpts: List[str] = []
    for excerpt in supporting_excerpts:
        clean_excerpt = (excerpt or "").strip()
        if not clean_excerpt:
            continue
        if _excerpt_matches_context(clean_excerpt, chunk_texts):
            verified_excerpts.append(clean_excerpt)
        else:
            rejected.append("Unverified quoted excerpt not matched verbatim in retrieved text")

    if rejected:
        warnings.append(
            f"Citation validator filtered {len(rejected)} unverified reference(s)."
        )

    return CitationValidationResult(
        validated_references=validated_refs,
        verified_excerpts=verified_excerpts,
        rejected_citations=rejected,
        warnings=warnings,
    )
