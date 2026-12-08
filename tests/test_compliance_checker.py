"""Tests for compliance checklist definitions, RAG assessment, and gap validation."""

from __future__ import annotations

from src.compliance_checker import (
    assess_single_criterion,
    get_default_checklist,
    run_compliance_assessment,
)
from src.document_retriever import DocumentRetriever
from src.schemas import (
    ComplianceAssessmentLLM,
    ComplianceStatus,
    ControlCriterion,
    ProcessedDocument,
    TextChunk,
)
from tests.conftest import StubLLMClient


def test_default_checklist_covers_all_14_categories() -> None:
    checklist = get_default_checklist()
    assert len(checklist) == 14
    categories = [c.category for c in checklist]
    assert "Access Control" in categories
    assert "Multi-Factor Authentication" in categories
    assert "Third-Party/Vendor Management" in categories
    assert "Privacy and Data Handling" in categories


def test_empty_retrieval_short_circuits_without_llm_call(
    sample_processed_doc: ProcessedDocument,
    sample_chunks_and_retriever: tuple[list[TextChunk], DocumentRetriever],
) -> None:
    _, retriever = sample_chunks_and_retriever
    stub = StubLLMClient()
    criterion = ControlCriterion(
        criterion_id="CTL-CUSTOM",
        category="Quantum Cryptography",
        title="Post-Quantum Key Exchange",
        description="Does the policy mandate post-quantum lattice algorithms?",
        keywords=["post-quantum", "lattice", "kyber"],
        is_custom=True,
    )
    finding = assess_single_criterion(criterion, retriever, stub)
    assert finding.status == ComplianceStatus.NOT_FOUND
    assert len(stub.calls) == 0


def test_compliance_assessment_aggregates_counts_and_validates_citations(
    sample_processed_doc: ProcessedDocument,
    sample_chunks_and_retriever: tuple[list[TextChunk], DocumentRetriever],
) -> None:
    chunks, retriever = sample_chunks_and_retriever
    password_chunk = next(c for c in chunks if c.page_number == 2)

    stub = StubLLMClient(
        responses_by_schema={
            ComplianceAssessmentLLM: ComplianceAssessmentLLM(
                status=ComplianceStatus.FOUND,
                evidence_summary="Page 2 specifies minimum 12-character passwords and 15-minute lockout.",
                cited_chunk_ids=[password_chunk.chunk_id],
                cited_pages=[2],
                supporting_excerpts=["minimum 12 characters and 15 minute lockout"],
                potential_gap="Rotation frequency is not explicitly stated in this short excerpt.",
                recommended_action="Verify password rotation or compromised-credential monitoring rules.",
                limitations="Automated review of retrieved excerpt only.",
            )
        }
    )

    criteria = [
        ControlCriterion(
            criterion_id="CTL-02",
            category="Password Management",
            title="Password Standards",
            description="Check password length and lockout thresholds.",
            keywords=["password", "12 characters", "lockout"],
        ),
        ControlCriterion(
            criterion_id="CTL-12",
            category="Change Management",
            title="Change Approvals",
            description="Check change advisory board and rollback plans.",
            keywords=["change management", "cab", "rollback"],
        ),
    ]

    result = run_compliance_assessment(sample_processed_doc, criteria, retriever, stub)
    assert result.total_criteria == 2
    assert result.found_count == 1
    assert result.not_found_count == 1
    assert result.findings[0].cited_pages == [2]
    assert result.findings[1].status == ComplianceStatus.NOT_FOUND
