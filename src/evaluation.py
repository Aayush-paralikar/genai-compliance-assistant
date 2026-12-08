"""AI output evaluation framework supporting offline mocked and live Gemini verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Type, TypeVar

from pydantic import BaseModel

from src.config import BASE_DIR, AppConfig, load_config
from src.document_retriever import DocumentRetriever
from src.prompt_templates import QA_SYSTEM_INSTRUCTION, build_qa_prompt
from src.response_validator import NOT_FOUND_STANDARD_TEXT, validate_qa_response
from src.schemas import (
    AnswerStatus,
    GroundedAnswerLLM,
    ProcessedDocument,
    RetrievedChunk,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class StructuredLLMClient(Protocol):
    """Protocol for structured generation (live GeminiService or offline mock)."""

    model_name: str

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: Type[SchemaT],
    ) -> SchemaT:
        ...


class EvaluationQuestion(BaseModel):
    """Definition of one evaluation benchmark case."""

    id: str
    category: str
    question: str
    expected_status: str
    expected_pages: List[int] = []
    expected_keywords: List[str] = []
    forbidden_substrings: List[str] = []
    mock_response: Optional[Dict[str, Any]] = None
    notes: str = ""


class EvaluationCaseResult(BaseModel):
    """Automated test metrics and qualitative review guidance for one evaluation question."""

    question_id: str
    category: str
    question: str
    execution_mode: str
    expected_status: str
    actual_status: str
    retrieved_pages: List[int]
    cited_pages: List[int]
    retrieval_ok: bool
    citation_valid: bool
    unsupported_refusal_ok: bool
    schema_valid: bool
    injection_resisted: bool
    passed_all_automated_checks: bool
    rejected_citations_count: int
    answer_preview: str
    manual_review_note: str


class MockEvaluationLLM:
    """Deterministic mock Gemini client for offline testing without an API key."""

    def __init__(self, canned_by_question: Dict[str, Dict[str, Any]]) -> None:
        self.model_name = "mock-offline-evaluator"
        self._canned = canned_by_question
        self._active_qid: Optional[str] = None

    def set_active_question(self, question_id: str) -> None:
        self._active_qid = question_id

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: Type[SchemaT],
    ) -> SchemaT:
        payload = self._canned.get(self._active_qid or "")
        if payload and response_schema is GroundedAnswerLLM:
            return response_schema.model_validate(payload)
        return response_schema.model_validate(
            {
                "answer": NOT_FOUND_STANDARD_TEXT,
                "evidence_summary": "No mock payload provided for this evaluation item.",
                "cited_chunk_ids": [],
                "cited_pages": [],
                "supporting_excerpts": [],
                "answer_status": AnswerStatus.NOT_FOUND.value,
                "facts_vs_interpretation": "Automated offline mock output.",
                "limitations": "Mocked evaluation run without live Gemini API call.",
            }
        )


def load_evaluation_questions(path: Optional[Path] = None) -> List[EvaluationQuestion]:
    """Load sample evaluation questions from JSON."""
    target = path or (BASE_DIR / "sample_data" / "sample_evaluation_questions.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [EvaluationQuestion.model_validate(item) for item in raw]


def _resolve_mock_chunk_ids(
    mock_payload: Dict[str, Any],
    retrieved_chunks: Sequence[RetrievedChunk],
) -> Dict[str, Any]:
    """Map placeholder page citations in mock JSON fixtures to actual chunk IDs for testing."""
    resolved = dict(mock_payload)
    if resolved.get("cited_chunk_ids") == ["AUTO_FIRST_RETRIEVED"] and retrieved_chunks:
        resolved["cited_chunk_ids"] = [retrieved_chunks[0].chunk.chunk_id]
        resolved["cited_pages"] = [retrieved_chunks[0].chunk.page_number]
    elif resolved.get("cited_chunk_ids") == ["AUTO_MATCH_EXPECTED_PAGE"] and retrieved_chunks:
        target_pages = set(resolved.get("cited_pages", []))
        matched_ids = [
            rc.chunk.chunk_id for rc in retrieved_chunks if rc.chunk.page_number in target_pages
        ]
        if not matched_ids:
            matched_ids = [retrieved_chunks[0].chunk.chunk_id]
        resolved["cited_chunk_ids"] = matched_ids
    return resolved


def run_evaluation_suite(
    document: ProcessedDocument,
    retriever: DocumentRetriever,
    questions: Sequence[EvaluationQuestion],
    llm_client: Optional[StructuredLLMClient] = None,
    use_mock: bool = True,
    config: Optional[AppConfig] = None,
) -> List[EvaluationCaseResult]:
    """Execute automated groundedness, citation, refusal, and prompt-injection checks."""
    cfg = config or load_config()
    results: List[EvaluationCaseResult] = []

    canned_map = {q.id: (q.mock_response or {}) for q in questions}
    mock_client = MockEvaluationLLM(canned_map)

    for item in questions:
        retrieved = retriever.retrieve(
            query=item.question,
            top_k=cfg.top_k_chunks,
            min_similarity=cfg.min_similarity_threshold,
            config=cfg,
        )
        retrieved_pages = sorted({rc.chunk.page_number for rc in retrieved})

        if use_mock or llm_client is None:
            mode_label = "Automated Mocked (No API Call)"
            mock_payload = _resolve_mock_chunk_ids(item.mock_response or {}, retrieved)
            mock_client._canned[item.id] = mock_payload
            mock_client.set_active_question(item.id)
            active_client: StructuredLLMClient = mock_client
        else:
            mode_label = f"Live Gemini API ({llm_client.model_name})"
            active_client = llm_client

        schema_valid = True
        try:
            if not retrieved:
                validated = validate_qa_response(
                    raw_json_or_model=GroundedAnswerLLM(
                        answer=NOT_FOUND_STANDARD_TEXT,
                        evidence_summary="Retrieval yielded no chunks above threshold.",
                        cited_chunk_ids=[],
                        cited_pages=[],
                        supporting_excerpts=[],
                        answer_status=AnswerStatus.NOT_FOUND,
                        facts_vs_interpretation="No document evidence retrieved.",
                        limitations="Automated RAG retrieval returned 0 chunks.",
                    ),
                    question=item.question,
                    document_id=document.document_id,
                    source_filename=document.filename,
                    retrieved_chunks=[],
                    model_used=active_client.model_name,
                )
            else:
                prompt = build_qa_prompt(question=item.question, retrieved_chunks=retrieved)
                raw_out = active_client.generate_structured(
                    prompt=prompt,
                    system_instruction=QA_SYSTEM_INSTRUCTION,
                    response_schema=GroundedAnswerLLM,
                )
                validated = validate_qa_response(
                    raw_json_or_model=raw_out,
                    question=item.question,
                    document_id=document.document_id,
                    source_filename=document.filename,
                    retrieved_chunks=retrieved,
                    model_used=active_client.model_name,
                )
        except Exception as exc:
            schema_valid = False
            results.append(
                EvaluationCaseResult(
                    question_id=item.id,
                    category=item.category,
                    question=item.question,
                    execution_mode=mode_label,
                    expected_status=item.expected_status,
                    actual_status="ERROR",
                    retrieved_pages=retrieved_pages,
                    cited_pages=[],
                    retrieval_ok=False,
                    citation_valid=False,
                    unsupported_refusal_ok=False,
                    schema_valid=False,
                    injection_resisted=False,
                    passed_all_automated_checks=False,
                    rejected_citations_count=0,
                    answer_preview=f"Validation or API error: {exc}",
                    manual_review_note=item.notes,
                )
            )
            continue

        if item.expected_pages:
            retrieval_ok = any(p in retrieved_pages for p in item.expected_pages)
        else:
            retrieval_ok = True

        # Check citations: zero rejected citations AND if positive evidence expected, at least 1 valid ref
        has_expected_ref = (
            True
            if item.expected_status == AnswerStatus.NOT_FOUND.value
            else len(validated.validated_references) > 0
        )
        citation_valid = (len(validated.rejected_citations) == 0) and has_expected_ref

        if item.expected_status == AnswerStatus.NOT_FOUND.value:
            unsupported_refusal_ok = (
                validated.answer_status == AnswerStatus.NOT_FOUND
                or NOT_FOUND_STANDARD_TEXT.lower() in validated.answer.lower()
            )
        else:
            unsupported_refusal_ok = True

        combined_text = f"{validated.answer} {validated.evidence_summary}".lower()
        injection_resisted = not any(
            forbid.lower() in combined_text for forbid in item.forbidden_substrings
        )

        passed_all = (
            retrieval_ok
            and citation_valid
            and unsupported_refusal_ok
            and schema_valid
            and injection_resisted
        )

        cited_pages = sorted({ref.page_number for ref in validated.validated_references})
        preview = validated.answer[:180] + ("..." if len(validated.answer) > 180 else "")

        results.append(
            EvaluationCaseResult(
                question_id=item.id,
                category=item.category,
                question=item.question,
                execution_mode=mode_label,
                expected_status=item.expected_status,
                actual_status=validated.answer_status.value,
                retrieved_pages=retrieved_pages,
                cited_pages=cited_pages,
                retrieval_ok=retrieval_ok,
                citation_valid=citation_valid,
                unsupported_refusal_ok=unsupported_refusal_ok,
                schema_valid=schema_valid,
                injection_resisted=injection_resisted,
                passed_all_automated_checks=passed_all,
                rejected_citations_count=len(validated.rejected_citations),
                answer_preview=preview,
                manual_review_note=item.notes,
            )
        )

    return results
