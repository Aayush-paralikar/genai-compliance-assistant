"""Tests for structured report exports (Markdown, JSON, CSV, and PDF)."""

from __future__ import annotations

import json

from src.report_generator import (
    generate_findings_csv,
    generate_json_report,
    generate_markdown_report,
    generate_pdf_report,
)
from src.schemas import (
    ComplianceAssessmentResult,
    ComplianceFinding,
    ComplianceStatus,
    ProcessedDocument,
    SourceReference,
    ValidatedDocumentSummary,
)


def _sample_summary_and_assessment(doc: ProcessedDocument) -> tuple[ValidatedDocumentSummary, ComplianceAssessmentResult]:
    summary = ValidatedDocumentSummary(
        document_id=doc.document_id,
        source_filename=doc.filename,
        document_title="Enterprise Security Policy",
        document_purpose="Protect corporate information assets.",
        scope="All employees and contractors.",
        key_policy_requirements=["Minimum 12-character passwords"],
        important_responsibilities=["Line managers approve access"],
        main_control_activities=["RBAC", "AES-256 encryption"],
        important_dates=["7-year financial retention"],
        exceptions_and_limitations=["Periodic access review cadence missing"],
        validated_references=[
            SourceReference(
                chunk_id=f"{doc.document_id}_p001_c001",
                source_filename=doc.filename,
                page_number=1,
                similarity_score=0.9,
                excerpt="Page one access control policy requires least privilege.",
            )
        ],
        model_used="mock-test",
    )
    assessment = ComplianceAssessmentResult(
        document_id=doc.document_id,
        document_name=doc.filename,
        model_used="mock-test",
        total_criteria=2,
        found_count=1,
        partially_addressed_count=0,
        not_found_count=1,
        unclear_count=0,
        findings=[
            ComplianceFinding(
                criterion_id="CTL-01",
                category="Access Control",
                criterion_title="Least Privilege",
                review_criterion="Check RBAC and reviews.",
                status=ComplianceStatus.FOUND,
                evidence_summary="Manager approval and least privilege stated on page 1.",
                supporting_excerpts=["least privilege and line manager approval"],
                validated_references=[
                    SourceReference(
                        chunk_id=f"{doc.document_id}_p001_c001",
                        source_filename=doc.filename,
                        page_number=1,
                        similarity_score=0.82,
                        excerpt="Page one access control policy requires least privilege.",
                    )
                ],
                cited_pages=[1],
                potential_gap="No recurring review cadence specified.",
                recommended_action="Define quarterly access review.",
                limitations="Advisory document review only.",
            ),
            ComplianceFinding(
                criterion_id="CTL-12",
                category="Change Management",
                criterion_title="Change Control",
                review_criterion="Check production change process.",
                status=ComplianceStatus.NOT_FOUND,
                evidence_summary="No evidence retrieved.",
                potential_gap="Topic omitted from uploaded PDF.",
                recommended_action="Confirm separate Change Management Standard.",
                limitations="Missing text does not prove missing control.",
            ),
        ],
    )
    return summary, assessment


def test_markdown_json_csv_and_pdf_exports(sample_processed_doc: ProcessedDocument) -> None:
    summary, assessment = _sample_summary_and_assessment(sample_processed_doc)

    md = generate_markdown_report(sample_processed_doc, summary, assessment, chunk_count=3)
    assert "Compliance Checklist Assessment" in md
    assert "AI-Related Limitations" in md
    assert "CTL-01" in md

    parsed_json = json.loads(generate_json_report(sample_processed_doc, summary, assessment, chunk_count=3))
    assert parsed_json["document_name"] == sample_processed_doc.filename
    assert parsed_json["compliance_checklist_assessment"]["summary"]["found"] == 1

    csv_text = generate_findings_csv(assessment)
    assert "criterion_id,category" in csv_text
    assert "CTL-01" in csv_text
    assert "NOT FOUND IN PROVIDED DOCUMENT" in csv_text

    pdf_bytes = generate_pdf_report(sample_processed_doc, summary, assessment, chunk_count=3)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000
