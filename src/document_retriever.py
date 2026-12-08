"""Lightweight TF-IDF + cosine similarity RAG retriever using Scikit-learn."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import AppConfig, load_config
from src.schemas import RetrievedChunk, TextChunk


class DocumentRetriever:
    """In-memory TF-IDF vector index and cosine similarity retriever for document chunks."""

    def __init__(self, chunks: Optional[List[TextChunk]] = None) -> None:
        self.chunks: List[TextChunk] = list(chunks) if chunks else []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._build_index()

    @property
    def is_ready(self) -> bool:
        """Return True if at least one chunk is indexed and searchable."""
        return self._vectorizer is not None and self._tfidf_matrix is not None and len(self.chunks) > 0

    def _build_index(self) -> None:
        """Fit the TF-IDF vectorizer over all chunk texts."""
        if not self.chunks:
            self._vectorizer = None
            self._tfidf_matrix = None
            return

        corpus = [chunk.text for chunk in self.chunks]
        try:
            vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9_-]*\b",
            )
            matrix = vectorizer.fit_transform(corpus)
        except ValueError:
            # Fallback when corpus contains only stop-words or very short tokens.
            vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words=None,
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            try:
                matrix = vectorizer.fit_transform(corpus)
            except ValueError:
                self._vectorizer = None
                self._tfidf_matrix = None
                return

        self._vectorizer = vectorizer
        self._tfidf_matrix = matrix

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
        config: Optional[AppConfig] = None,
    ) -> List[RetrievedChunk]:
        """Retrieve the top-k most relevant chunks for a user query or control criterion."""
        cfg = config or load_config()
        k = top_k if top_k is not None else cfg.top_k_chunks
        threshold = (
            min_similarity if min_similarity is not None else cfg.min_similarity_threshold
        )

        if not query or not query.strip() or not self.is_ready or k <= 0:
            return []

        query_vec = self._vectorizer.transform([query.strip()])
        scores = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

        if scores.size == 0:
            return []

        ranked_indices = np.argsort(scores)[::-1]
        results: List[RetrievedChunk] = []

        for idx in ranked_indices:
            score = float(scores[idx])
            if score < threshold:
                break
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(idx)],
                    similarity_score=round(min(max(score, 0.0), 1.0), 4),
                    rank=len(results) + 1,
                )
            )
            if len(results) >= k:
                break

        return results

    def get_representative_chunks(self, max_chunks: int = 8) -> List[RetrievedChunk]:
        """Select representative chunks spread evenly across document pages for summarization."""
        if not self.chunks or max_chunks <= 0:
            return []

        total = len(self.chunks)
        if total <= max_chunks:
            selected_indices = list(range(total))
        else:
            # Always include chunk 0 (title/purpose/scope) and spread across remaining chunks.
            positions = np.linspace(0, total - 1, num=max_chunks, dtype=int)
            selected_indices = sorted(set(int(pos) for pos in positions))

        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                similarity_score=1.0,
                rank=rank_idx + 1,
            )
            for rank_idx, idx in enumerate(selected_indices)
        ]


def format_no_evidence_message(query: str) -> str:
    """Return a clear, transparent message when retrieval yields no relevant excerpts."""
    return (
        "No sufficiently relevant document excerpts were retrieved for this query "
        f"('{query.strip()}'). This indicates the uploaded policy may not contain "
        "matching terminology or coverage for this topic."
    )
