"""Pydantic data models for document processing, RAG retrieval, AI outputs, and reports."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


def utc_timestamp_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class PageText(BaseModel):
    """Extracted text and quality diagnostics for a single PDF page."""

    page_number: int = Field(ge=1, description="1-based original PDF page number.")
    text: str = Field(default="", description="Cleaned extracted text from this page.")
    char_count: int = Field(default=0, ge=0)
    word_count: int = Field(default=0, ge=0)
    has_extractable_text: bool = Field(default=False)
    image_count: int = Field(default=0, ge=0)
    ocr_warning: bool = Field(default=False)


class ProcessedDocument(BaseModel):
    """Complete extracted document representation and metadata."""

    document_id: str
    filename: str
    file_size_bytes: int = Field(ge=0)
    page_count: int = Field(ge=1)
    pages_with_text: int = Field(ge=0)
    empty_page_numbers: List[int] = Field(default_factory=list)
    total_characters: int = Field(ge=0)
    total_words: int = Field(ge=0)
    is_scanned_warning: bool = Field(default=False)
    warnings: List[str] = Field(default_factory=list)
    pages: List[PageText] = Field(default_factory=list)
    processed_at: str = Field(default_factory=utc_timestamp_iso)


class TextChunk(BaseModel):
    """A page-grounded chunk of extracted document text."""

    chunk_id: str
    document_id: str
    source_filename: str
    page_number: int = Field(ge=1)
    chunk_index_on_page: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str


class RetrievedChunk(BaseModel):
    """A retrieved chunk paired with its cosine similarity score and rank."""

    chunk: TextChunk
    similarity_score: float = Field(ge=0.0, le=1.0)
    rank: int = Field(ge=1)


class AnswerStatus(str, Enum):
    """Grounded verification status for Q&A responses."""

    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    NOT_FOUND = "NOT_FOUND"
    CONFLICTING = "CONFLICTING"
    UNCLEAR = "UNCLEAR"


class SourceReference(BaseModel):
    """Validated reference pointing to an actual retrieved chunk."""

    chunk_id: str
    source_filename: str
    page_number: int = Field(ge=1)
    similarity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    excerpt: str


class GroundedAnswerLLM(BaseModel):
    """Schema requested from Gemini for grounded document Q&A."""

    answer: str = Field(
        description=(
            "Direct, concise answer grounded strictly in the retrieved excerpts. "
            "If unavailable, state: 'This information was not found in the provided document.'"
        )
    )
    evidence_summary: str = Field(
        description="Summary of what the retrieved excerpts explicitly state versus omit."
    )
    cited_chunk_ids: List[str] = Field(
        default_factory=list,
        description="Exact chunk_id strings from the retrieved evidence that support this answer.",
    )
    cited_pages: List[int] = Field(
        default_factory=list,
        description="1-based page numbers corresponding strictly to the cited_chunk_ids.",
    )
    supporting_excerpts: List[str] = Field(
        default_factory=list,
        description="Short verbatim excerpts copied directly from the retrieved chunks.",
    )
    answer_status: AnswerStatus = Field(
        description="One of SUPPORTED, PARTIALLY_SUPPORTED, NOT_FOUND, CONFLICTING, or UNCERTAIN."
    )
    facts_vs_interpretation: str = Field(
        description="Clear separation between stated policy facts and analyst interpretation."
    )
    limitations: str = Field(
        description="Specific caveats, missing context, ambiguities, and human-review guidance."
    )


class ValidatedAnswer(BaseModel):
    """Post-validated Q&A response with verified citations and retrieved evidence."""

    question: str
    document_id: str
    source_filename: str
    answer: str
    evidence_summary: str
    answer_status: AnswerStatus
    facts_vs_interpretation: str
    limitations: str
    validated_references: List[SourceReference] = Field(default_factory=list)
    supporting_excerpts: List[str] = Field(default_factory=list)
    rejected_citations: List[str] = Field(default_factory=list)
    validation_warnings: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    model_used: str = ""
    created_at: str = Field(default_factory=utc_timestamp_iso)


class DocumentSummaryLLM(BaseModel):
    """Schema requested from Gemini for structured executive policy summarization."""

    document_title: str = Field(
        description="Document title as stated in the retrieved policy text, or 'Not specified in retrieved excerpts'."
    )
    document_purpose: str = Field(description="Stated purpose of the policy document.")
    scope: str = Field(description="Stated scope (applicability to personnel, systems, vendors, data).")
    key_policy_requirements: List[str] = Field(
        default_factory=list,
        description="Major mandatory rules or requirements stated in the policy.",
    )
    important_responsibilities: List[str] = Field(
        default_factory=list,
        description="Explicitly assigned roles and responsibilities without inventing owners.",
    )
    main_control_activities: List[str] = Field(
        default_factory=list,
        description="Specific technical, operational, or administrative control activities described.",
    )
    important_dates: List[str] = Field(
        default_factory=list,
        description="Effective dates, review cycles, retention timelines, or reporting deadlines stated.",
    )
    exceptions_and_limitations: List[str] = Field(
        default_factory=list,
        description="Stated exceptions, exclusions, ambiguities, or missing details.",
    )
    cited_chunk_ids: List[str] = Field(
        default_factory=list,
        description="Exact chunk_id values from the supplied excerpts supporting the summary.",
    )
    cited_pages: List[int] = Field(
        default_factory=list,
        description="1-based page numbers matching cited_chunk_ids.",
    )


class ValidatedDocumentSummary(BaseModel):
    """Post-validated executive summary with verified references."""

    document_id: str
    source_filename: str
    document_title: str
    document_purpose: str
    scope: str
    key_policy_requirements: List[str] = Field(default_factory=list)
    important_responsibilities: List[str] = Field(default_factory=list)
    main_control_activities: List[str] = Field(default_factory=list)
    important_dates: List[str] = Field(default_factory=list)
    exceptions_and_limitations: List[str] = Field(default_factory=list)
    validated_references: List[SourceReference] = Field(default_factory=list)
    rejected_citations: List[str] = Field(default_factory=list)
    validation_warnings: List[str] = Field(default_factory=list)
    model_used: str = ""
    disclaimer: str = (
        "This AI-generated summary reflects only retrieved excerpts from the uploaded document "
        "and requires human analyst verification before formal reliance."
    )
    created_at: str = Field(default_factory=utc_timestamp_iso)


class ComplianceStatus(str, Enum):
    """Standardized control-checklist review assessment statuses."""

    FOUND = "FOUND"
    PARTIALLY_ADDRESSED = "PARTIALLY ADDRESSED"
    NOT_FOUND = "NOT FOUND IN PROVIDED DOCUMENT"
    UNCLEAR = "UNCLEAR"


class ControlCriterion(BaseModel):
    """Configurable control checklist item used for document review."""

    criterion_id: str
    category: str
    title: str
    description: str
    keywords: List[str] = Field(default_factory=list)
    is_custom: bool = False


class ComplianceAssessmentLLM(BaseModel):
    """Schema requested from Gemini when evaluating one control criterion."""

    status: ComplianceStatus = Field(
        description=(
            "One of: 'FOUND', 'PARTIALLY ADDRESSED', 'NOT FOUND IN PROVIDED DOCUMENT', or 'UNCLEAR'."
        )
    )
    evidence_summary: str = Field(
        description="Objective summary of what the retrieved document excerpts say about this criterion."
    )
    cited_chunk_ids: List[str] = Field(
        default_factory=list,
        description="Exact chunk_id strings from retrieved evidence used in this assessment.",
    )
    cited_pages: List[int] = Field(
        default_factory=list,
        description="1-based page numbers corresponding to cited_chunk_ids.",
    )
    supporting_excerpts: List[str] = Field(
        default_factory=list,
        description="Short verbatim quotes from the retrieved excerpts.",
    )
    potential_gap: str = Field(
        description=(
            "Documentation gaps, missing operational specifics (timelines, owners, scope), or ambiguities. "
            "Never state that a missing item proves the control does not exist in practice."
        )
    )
    recommended_action: str = Field(
        description="Practical follow-up review question, policy clarification, or control improvement for human reviewers."
    )
    limitations: str = Field(
        description="Assessment caveats and scope limitations."
    )


class ComplianceFinding(BaseModel):
    """Validated compliance checklist finding for a single review criterion."""

    criterion_id: str
    category: str
    criterion_title: str
    review_criterion: str
    status: ComplianceStatus
    evidence_summary: str
    supporting_excerpts: List[str] = Field(default_factory=list)
    validated_references: List[SourceReference] = Field(default_factory=list)
    cited_pages: List[int] = Field(default_factory=list)
    potential_gap: str
    recommended_action: str
    limitations: str
    rejected_citations: List[str] = Field(default_factory=list)
    validation_warnings: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)


class ComplianceAssessmentResult(BaseModel):
    """Complete checklist review output across all evaluated criteria."""

    document_id: str
    document_name: str
    assessed_at: str = Field(default_factory=utc_timestamp_iso)
    model_used: str = ""
    total_criteria: int = Field(ge=0)
    found_count: int = Field(ge=0)
    partially_addressed_count: int = Field(ge=0)
    not_found_count: int = Field(ge=0)
    unclear_count: int = Field(ge=0)
    findings: List[ComplianceFinding] = Field(default_factory=list)
    disclaimer: str = (
        "Document-review indicators only, not legal compliance scores or formal audit certifications. "
        "'NOT FOUND IN PROVIDED DOCUMENT' indicates no evidence was retrieved from this document and "
        "does not prove the control is absent in practice."
    )
