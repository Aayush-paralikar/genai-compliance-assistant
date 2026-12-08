"""Structured output parsing, citation verification, and AI guardrail validation."""

from __future__ import annotations

import json
import re
from typing import List, Sequence, Type, TypeVar

from pydantic import BaseModel, ValidationError

from src.citation_manager import validate_citations
from src.schemas import (
    AnswerStatus,
    ComplianceAssessmentLLM,
    ComplianceFinding,
    ComplianceStatus,
    ControlCriterion,
    DocumentSummaryLLM,
    GroundedAnswerLLM,
    RetrievedChunk,
    ValidatedAnswer,
    ValidatedDocumentSummary,
)

ModelT = TypeVar("ModelT", bound=BaseModel)

NOT_FOUND_STANDARD_TEXT = "This information was not found in the provided document."
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_SECRET_PATTERN_RE = re.compile(r"(AIza[0-9A-Za-z\-_]{20,}|GEMINI_API_KEY\s*=)", re.IGNORECASE)


class ResponseValidationError(Exception):
    """Raised when an AI response fails JSON parsing or Pydantic schema validation."""


def sanitize_output_text(text: str) -> str:
    """Redact accidental secret-like strings if they ever appear in generated text."""
    if not text:
        return ""
    return _SECRET_PATTERN_RE.sub("[REDACTED_CREDENTIAL]", text).strip()


def extract_json_payload(raw_text: str) -> str:
    """Strip optional markdown code fences and isolate JSON object text."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ResponseValidationError("Model returned an empty response.")

    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]

    raise ResponseValidationError("Model response did not contain a valid JSON object.")


def parse_structured_response(raw_text: str, schema_cls: Type[ModelT]) -> ModelT:
    """Parse and validate raw model JSON text against a Pydantic schema."""
    json_str = extract_json_payload(raw_text)
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise ResponseValidationError(
            f"Malformed JSON in model output: {exc.msg}"
        ) from exc

    try:
        return schema_cls.model_validate(data)
    except ValidationError as exc:
        raise ResponseValidationError(
            f"Model output failed schema validation ({schema_cls.__name__}): {exc.error_count()} issue(s)."
        ) from exc


def validate_qa_response(
    raw_json_or_model: str | GroundedAnswerLLM,
    question: str,
    document_id: str,
    source_filename: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    model_used: str = "",
) -> ValidatedAnswer:
    """Validate a Q&A response against retrieved evidence and enforce citation controls."""
    if isinstance(raw_json_or_model, GroundedAnswerLLM):
        parsed = raw_json_or_model
    else:
        parsed = parse_structured_response(raw_json_or_model, GroundedAnswerLLM)

    citation_check = validate_citations(
        cited_chunk_ids=parsed.cited_chunk_ids,
        cited_pages=parsed.cited_pages,
        supporting_excerpts=parsed.supporting_excerpts,
        retrieved_chunks=retrieved_chunks,
    )

    warnings: List[str] = list(citation_check.warnings)
    answer_status = parsed.answer_status
    answer_text = sanitize_output_text(parsed.answer)
    evidence_summary = sanitize_output_text(parsed.evidence_summary)
    facts_vs_interp = sanitize_output_text(parsed.facts_vs_interpretation)
    limitations = sanitize_output_text(parsed.limitations)

    if not retrieved_chunks:
        answer_status = AnswerStatus.NOT_FOUND
        answer_text = NOT_FOUND_STANDARD_TEXT
        warnings.append("No relevant document chunks cleared the retrieval similarity threshold.")
    elif answer_status == AnswerStatus.NOT_FOUND:
        if NOT_FOUND_STANDARD_TEXT.lower() not in answer_text.lower():
            answer_text = f"{NOT_FOUND_STANDARD_TEXT} {answer_text}".strip()
    elif not citation_check.validated_references:
        warnings.append(
            "Model answer lacked verifiable chunk citations; status downgraded to UNCLEAR for analyst verification."
        )
        answer_status = AnswerStatus.UNCLEAR

    if not limitations:
        limitations = (
            "Automated RAG output based only on top retrieved excerpts; verify the full source policy manually."
        )

    return ValidatedAnswer(
        question=question.strip(),
        document_id=document_id,
        source_filename=source_filename,
        answer=answer_text,
        evidence_summary=evidence_summary,
        answer_status=answer_status,
        facts_vs_interpretation=facts_vs_interp,
        limitations=limitations,
        validated_references=citation_check.validated_references,
        supporting_excerpts=citation_check.verified_excerpts,
        rejected_citations=citation_check.rejected_citations,
        validation_warnings=warnings,
        retrieved_chunks=list(retrieved_chunks),
        model_used=model_used,
    )


def validate_summary_response(
    raw_json_or_model: str | DocumentSummaryLLM,
    document_id: str,
    source_filename: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    model_used: str = "",
) -> ValidatedDocumentSummary:
    """Validate an executive document summary and its page citations."""
    if isinstance(raw_json_or_model, DocumentSummaryLLM):
        parsed = raw_json_or_model
    else:
        parsed = parse_structured_response(raw_json_or_model, DocumentSummaryLLM)

    citation_check = validate_citations(
        cited_chunk_ids=parsed.cited_chunk_ids,
        cited_pages=parsed.cited_pages,
        supporting_excerpts=[],
        retrieved_chunks=retrieved_chunks,
    )

    warnings = list(citation_check.warnings)
    if retrieved_chunks and not citation_check.validated_references:
        warnings.append(
            "Summary omitted valid chunk citations; review representative source pages manually."
        )

    return ValidatedDocumentSummary(
        document_id=document_id,
        source_filename=source_filename,
        document_title=sanitize_output_text(parsed.document_title) or source_filename,
        document_purpose=sanitize_output_text(parsed.document_purpose) or "Not specified in retrieved excerpts.",
        scope=sanitize_output_text(parsed.scope) or "Not specified in retrieved excerpts.",
        key_policy_requirements=[sanitize_output_text(x) for x in parsed.key_policy_requirements if x.strip()],
        important_responsibilities=[sanitize_output_text(x) for x in parsed.important_responsibilities if x.strip()],
        main_control_activities=[sanitize_output_text(x) for x in parsed.main_control_activities if x.strip()],
        important_dates=[sanitize_output_text(x) for x in parsed.important_dates if x.strip()],
        exceptions_and_limitations=[sanitize_output_text(x) for x in parsed.exceptions_and_limitations if x.strip()],
        validated_references=citation_check.validated_references,
        rejected_citations=citation_check.rejected_citations,
        validation_warnings=warnings,
        model_used=model_used,
    )


def validate_compliance_response(
    raw_json_or_model: str | ComplianceAssessmentLLM,
    criterion: ControlCriterion,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> ComplianceFinding:
    """Validate one compliance checklist finding and verify all cited references."""
    if isinstance(raw_json_or_model, ComplianceAssessmentLLM):
        parsed = raw_json_or_model
    else:
        parsed = parse_structured_response(raw_json_or_model, ComplianceAssessmentLLM)

    citation_check = validate_citations(
        cited_chunk_ids=parsed.cited_chunk_ids,
        cited_pages=parsed.cited_pages,
        supporting_excerpts=parsed.supporting_excerpts,
        retrieved_chunks=retrieved_chunks,
    )

    warnings = list(citation_check.warnings)
    status = parsed.status

    if not retrieved_chunks:
        status = ComplianceStatus.NOT_FOUND
    elif status in (ComplianceStatus.FOUND, ComplianceStatus.PARTIALLY_ADDRESSED) and not citation_check.validated_references:
        warnings.append(
            "Assessment claimed policy coverage without valid retrieved chunk citations; downgraded to UNCLEAR."
        )
        status = ComplianceStatus.UNCLEAR

    cited_pages = sorted({ref.page_number for ref in citation_check.validated_references})

    return ComplianceFinding(
        criterion_id=criterion.criterion_id,
        category=criterion.category,
        criterion_title=criterion.title,
        review_criterion=criterion.description,
        status=status,
        evidence_summary=sanitize_output_text(parsed.evidence_summary),
        supporting_excerpts=citation_check.verified_excerpts,
        validated_references=citation_check.validated_references,
        cited_pages=cited_pages,
        potential_gap=sanitize_output_text(parsed.potential_gap),
        recommended_action=sanitize_output_text(parsed.recommended_action),
        limitations=sanitize_output_text(parsed.limitations)
        or "Automated document review criterion only; requires human analyst verification.",
        rejected_citations=citation_check.rejected_citations,
        validation_warnings=warnings,
        retrieved_chunks=list(retrieved_chunks),
    )
