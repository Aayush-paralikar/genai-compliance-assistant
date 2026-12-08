"""Grounded executive policy summarization using representative RAG excerpts."""

from __future__ import annotations

from typing import List, Protocol, Sequence, Type, TypeVar

from pydantic import BaseModel

from src.config import AppConfig, load_config
from src.document_retriever import DocumentRetriever
from src.prompt_templates import SUMMARY_SYSTEM_INSTRUCTION, build_summary_prompt
from src.response_validator import validate_summary_response
from src.schemas import (
    DocumentSummaryLLM,
    ProcessedDocument,
    RetrievedChunk,
    ValidatedDocumentSummary,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class StructuredLLMClient(Protocol):
    """Protocol implemented by GeminiService and deterministic test mocks."""

    model_name: str

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: Type[SchemaT],
    ) -> SchemaT:
        ...


def select_summary_chunks(
    retriever: DocumentRetriever,
    max_chunks: int = 10,
) -> List[RetrievedChunk]:
    """Combine evenly spaced chunks with targeted structural policy queries."""
    if not retriever.is_ready:
        return []

    by_id = {}
    for rc in retriever.get_representative_chunks(max_chunks=max(4, max_chunks // 2)):
        by_id[rc.chunk.chunk_id] = rc

    structural_queries = (
        "policy purpose scope applicability owner effective date",
        "roles responsibilities exceptions limitations compliance review",
    )
    for q in structural_queries:
        for rc in retriever.retrieve(q, top_k=3, min_similarity=0.01):
            if rc.chunk.chunk_id not in by_id:
                by_id[rc.chunk.chunk_id] = rc
            if len(by_id) >= max_chunks:
                break
        if len(by_id) >= max_chunks:
            break

    ordered = sorted(
        by_id.values(),
        key=lambda item: (item.chunk.page_number, item.chunk.chunk_index_on_page),
    )[:max_chunks]

    return [
        RetrievedChunk(
            chunk=item.chunk,
            similarity_score=item.similarity_score,
            rank=idx + 1,
        )
        for idx, item in enumerate(ordered)
    ]


def generate_document_summary(
    document: ProcessedDocument,
    retriever: DocumentRetriever,
    llm_client: StructuredLLMClient,
    config: AppConfig | None = None,
    max_chunks: int = 10,
) -> ValidatedDocumentSummary:
    """Generate and validate an executive summary grounded in retrieved policy chunks."""
    _ = config or load_config()
    selected_chunks: Sequence[RetrievedChunk] = select_summary_chunks(
        retriever=retriever,
        max_chunks=max_chunks,
    )

    if not selected_chunks:
        return ValidatedDocumentSummary(
            document_id=document.document_id,
            source_filename=document.filename,
            document_title=document.filename,
            document_purpose="No extractable text was available in this document to summarize.",
            scope="Not available due to lack of extractable text.",
            key_policy_requirements=[],
            important_responsibilities=[],
            main_control_activities=[],
            important_dates=[],
            exceptions_and_limitations=[
                "Document contained no extractable text; OCR may be required before summarization."
            ],
            validation_warnings=[
                "Summarization skipped because no text chunks were generated from the PDF."
            ],
            model_used=getattr(llm_client, "model_name", ""),
        )

    prompt = build_summary_prompt(
        filename=document.filename,
        page_count=document.page_count,
        retrieved_chunks=selected_chunks,
    )
    raw_summary = llm_client.generate_structured(
        prompt=prompt,
        system_instruction=SUMMARY_SYSTEM_INSTRUCTION,
        response_schema=DocumentSummaryLLM,
    )
    return validate_summary_response(
        raw_json_or_model=raw_summary,
        document_id=document.document_id,
        source_filename=document.filename,
        retrieved_chunks=selected_chunks,
        model_used=getattr(llm_client, "model_name", ""),
    )


def summary_to_markdown(summary: ValidatedDocumentSummary) -> str:
    """Render a validated executive summary as clean Markdown for display or download."""
    def _bullet_lines(items: Sequence[str]) -> str:
        if not items:
            return "- Not specified in retrieved excerpts."
        return "\n".join(f"- {item}" for item in items)

    refs = (
        "\n".join(
            f"- **{ref.source_filename}** — Page {ref.page_number} (`{ref.chunk_id}`)"
            for ref in summary.validated_references
        )
        if summary.validated_references
        else "- No specific verified chunk citations returned."
    )

    return f"""# Executive Policy Summary: {summary.document_title}

- **Source Document:** {summary.source_filename}
- **Generated At:** {summary.created_at}
- **Model Used:** {summary.model_used or "Not specified"}

## Purpose
{summary.document_purpose}

## Scope
{summary.scope}

## Key Policy Requirements
{_bullet_lines(summary.key_policy_requirements)}

## Important Responsibilities
{_bullet_lines(summary.important_responsibilities)}

## Main Control Activities
{_bullet_lines(summary.main_control_activities)}

## Important Dates & Review Cycles
{_bullet_lines(summary.important_dates)}

## Exceptions & Limitations
{_bullet_lines(summary.exceptions_and_limitations)}

## Validated Source References
{refs}

---
*Disclaimer: {summary.disclaimer}*
"""
