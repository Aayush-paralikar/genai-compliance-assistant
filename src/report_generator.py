"""Structured compliance review report generation in Markdown, JSON, CSV, and PDF."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Optional

from fpdf import FPDF

from src.schemas import (
    ComplianceAssessmentResult,
    ComplianceStatus,
    ProcessedDocument,
    ValidatedDocumentSummary,
    utc_timestamp_iso,
)


def _safe_pdf_text(value: str) -> str:
    """Normalize Unicode punctuation to Latin-1-safe characters for built-in PDF fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u00a0": " ",
    }
    text = value or ""
    for src_char, dst_char in replacements.items():
        text = text.replace(src_char, dst_char)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def build_report_payload(
    document: ProcessedDocument,
    summary: Optional[ValidatedDocumentSummary] = None,
    assessment: Optional[ComplianceAssessmentResult] = None,
    chunk_count: int = 0,
) -> Dict[str, Any]:
    """Assemble a canonical dictionary containing all 14 structured report sections."""
    generated_at = utc_timestamp_iso()

    exec_summary = (
        summary.document_purpose
        if summary
        else "Executive document summary was not generated in this session."
    )
    scope_text = (
        summary.scope
        if summary
        else (
            f"Automated TF-IDF retrieval and structured document review over {document.page_count} page(s) "
            f"of '{document.filename}' against internal control review criteria."
        )
    )
    key_requirements = (
        summary.key_policy_requirements
        if summary and summary.key_policy_requirements
        else ["No AI-generated requirements list recorded in this session."]
    )

    findings_rows: List[Dict[str, Any]] = []
    gaps: List[Dict[str, Any]] = []
    evidence_entries: List[Dict[str, Any]] = []
    recommendations: List[Dict[str, Any]] = []

    if assessment:
        for finding in assessment.findings:
            pages_str = ", ".join(f"p.{p}" for p in finding.cited_pages) if finding.cited_pages else "None"
            findings_rows.append(
                {
                    "criterion_id": finding.criterion_id,
                    "category": finding.category,
                    "criterion_title": finding.criterion_title,
                    "status": finding.status.value,
                    "cited_pages": finding.cited_pages,
                    "pages_display": pages_str,
                    "evidence_summary": finding.evidence_summary,
                    "potential_gap": finding.potential_gap,
                    "recommended_action": finding.recommended_action,
                    "limitations": finding.limitations,
                }
            )
            if finding.status != ComplianceStatus.FOUND and finding.potential_gap:
                gaps.append(
                    {
                        "criterion_id": finding.criterion_id,
                        "category": finding.category,
                        "status": finding.status.value,
                        "gap": finding.potential_gap,
                    }
                )
            if finding.validated_references:
                evidence_entries.append(
                    {
                        "criterion_id": finding.criterion_id,
                        "category": finding.category,
                        "references": [
                            {
                                "source_filename": ref.source_filename,
                                "page_number": ref.page_number,
                                "chunk_id": ref.chunk_id,
                                "similarity_score": ref.similarity_score,
                                "excerpt": ref.excerpt,
                            }
                            for ref in finding.validated_references
                        ],
                    }
                )
            if finding.recommended_action:
                recommendations.append(
                    {
                        "criterion_id": finding.criterion_id,
                        "category": finding.category,
                        "recommendation": finding.recommended_action,
                    }
                )

    checklist_summary = (
        {
            "total_criteria_reviewed": assessment.total_criteria,
            "found": assessment.found_count,
            "partially_addressed": assessment.partially_addressed_count,
            "not_found_in_provided_document": assessment.not_found_count,
            "unclear": assessment.unclear_count,
            "model_used": assessment.model_used,
            "assessed_at": assessment.assessed_at,
            "label_note": "Document-review indicators only (not legal compliance scores).",
        }
        if assessment
        else {
            "total_criteria_reviewed": 0,
            "found": 0,
            "partially_addressed": 0,
            "not_found_in_provided_document": 0,
            "unclear": 0,
            "label_note": "Compliance checklist assessment has not been executed yet in this session.",
        }
    )

    return {
        "report_title": f"Policy and Compliance Document Review Report — {document.filename}",
        "generated_at": generated_at,
        "document_name": document.filename,
        "document_processing_details": {
            "document_id": document.document_id,
            "file_size_bytes": document.file_size_bytes,
            "page_count": document.page_count,
            "pages_with_text": document.pages_with_text,
            "empty_page_numbers": document.empty_page_numbers,
            "total_characters": document.total_characters,
            "total_words": document.total_words,
            "total_chunks_indexed": chunk_count,
            "scanned_pdf_warning": document.is_scanned_warning,
            "processing_warnings": document.warnings,
            "processed_at": document.processed_at,
        },
        "executive_summary": exec_summary,
        "scope_of_review": scope_text,
        "key_policy_requirements": key_requirements,
        "compliance_checklist_assessment": {
            "summary": checklist_summary,
            "findings": findings_rows,
        },
        "identified_potential_documentation_gaps": gaps,
        "supporting_evidence_and_page_references": evidence_entries,
        "suggested_control_improvements": recommendations,
        "ai_related_limitations": [
            "Retrieval uses lexical TF-IDF + cosine similarity; synonyms or non-standard terminology may be missed.",
            "AI outputs are probabilistic and bounded to top retrieved chunks rather than holistic legal interpretation.",
            "'NOT FOUND IN PROVIDED DOCUMENT' indicates missing text in this PDF only, not absence of real-world controls.",
            "Scanned or image-only PDFs without embedded text require OCR prior to analysis.",
        ],
        "data_privacy_considerations": [
            "PDF extraction and TF-IDF indexing execute locally in memory; uploaded PDFs are not permanently stored by default.",
            "Only retrieved policy excerpts (not the full file unless covered by excerpts) are transmitted to Google Gemini after explicit user consent.",
            "API requests set store=false on the Gemini Interactions API where supported to opt out of server-side interaction storage.",
            "Do not upload confidential client, personal, or regulated data for unapproved external API processing.",
        ],
        "human_review_recommendations": [
            "Qualified risk, compliance, and legal professionals must verify every finding against the full source policy and related corporate standards.",
            "Confirm operational control effectiveness via interviews, walkthroughs, and evidence sampling rather than policy wording alone.",
            "Investigate any UNCLEAR or PARTIALLY ADDRESSED items with designated policy owners.",
        ],
        "conclusion": (
            f"This automated review inspected '{document.filename}' ({document.page_count} pages, "
            f"{chunk_count} indexed chunks). "
            + (
                f"Across {assessment.total_criteria} review criteria: {assessment.found_count} FOUND, "
                f"{assessment.partially_addressed_count} PARTIALLY ADDRESSED, "
                f"{assessment.not_found_count} NOT FOUND IN PROVIDED DOCUMENT, and "
                f"{assessment.unclear_count} UNCLEAR. "
                if assessment
                else "No checklist assessment has been executed yet. "
            )
            + "These results support human compliance review and do not constitute legal advice or audit certification."
        ),
    }


def generate_markdown_report(
    document: ProcessedDocument,
    summary: Optional[ValidatedDocumentSummary] = None,
    assessment: Optional[ComplianceAssessmentResult] = None,
    chunk_count: int = 0,
) -> str:
    """Export all 14 compliance review report sections as structured Markdown."""
    data = build_report_payload(document, summary, assessment, chunk_count)
    proc = data["document_processing_details"]
    ck_summary = data["compliance_checklist_assessment"]["summary"]
    findings = data["compliance_checklist_assessment"]["findings"]

    lines = [
        f"# 1. {data['report_title']}",
        f"*Generated: {data['generated_at']}*",
        "",
        "## 2. Document Name",
        f"- **Filename:** {data['document_name']} (`{proc['document_id']}`)",
        "",
        "## 3. Document Processing Details",
        f"- **Total Pages:** {proc['page_count']} (Pages with extractable text: {proc['pages_with_text']})",
        f"- **File Size:** {proc['file_size_bytes']:,} bytes",
        f"- **Extracted Volume:** {proc['total_words']:,} words / {proc['total_characters']:,} characters",
        f"- **Indexed Text Chunks:** {proc['total_chunks_indexed']}",
        f"- **Scanned PDF Warning:** {'Yes' if proc['scanned_pdf_warning'] else 'No'}",
        "",
        "## 4. Executive Summary",
        data["executive_summary"],
        "",
        "## 5. Scope of Review",
        data["scope_of_review"],
        "",
        "## 6. Key Policy Requirements",
        *[f"- {req}" for req in data["key_policy_requirements"]],
        "",
        "## 7. Compliance Checklist Assessment",
        f"> **Note:** {ck_summary['label_note']}",
        "",
        f"- **Total Criteria Reviewed:** {ck_summary['total_criteria_reviewed']}",
        f"- **FOUND:** {ck_summary['found']}",
        f"- **PARTIALLY ADDRESSED:** {ck_summary['partially_addressed']}",
        f"- **NOT FOUND IN PROVIDED DOCUMENT:** {ck_summary['not_found_in_provided_document']}",
        f"- **UNCLEAR:** {ck_summary['unclear']}",
        "",
    ]

    if findings:
        lines.extend(
            [
                "| ID | Category | Status | Pages | Evidence Summary |",
                "|---|---|---|---|---|",
            ]
        )
        for row in findings:
            ev = row["evidence_summary"].replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {row['criterion_id']} | {row['category']} | {row['status']} | {row['pages_display']} | {ev} |"
            )
    else:
        lines.append("*No compliance checklist findings recorded yet.*")

    lines.extend(["", "## 8. Identified Potential Documentation Gaps"])
    if data["identified_potential_documentation_gaps"]:
        for item in data["identified_potential_documentation_gaps"]:
            lines.append(
                f"- **[{item['criterion_id']} — {item['category']}] ({item['status']}):** {item['gap']}"
            )
    else:
        lines.append("- No documentation gaps logged in this session.")

    lines.extend(["", "## 9. Supporting Evidence and Page References"])
    if data["supporting_evidence_and_page_references"]:
        for entry in data["supporting_evidence_and_page_references"]:
            lines.append(f"### {entry['criterion_id']} — {entry['category']}")
            for ref in entry["references"]:
                lines.append(
                    f"- **Page {ref['page_number']}** (`{ref['chunk_id']}`, similarity={ref['similarity_score']:.3f}): "
                    f"\"{ref['excerpt']}\""
                )
    else:
        lines.append("- No supporting evidence references available yet.")

    lines.extend(["", "## 10. Suggested Control Improvements"])
    if data["suggested_control_improvements"]:
        for item in data["suggested_control_improvements"]:
            lines.append(f"- **[{item['criterion_id']} — {item['category']}]:** {item['recommendation']}")
    else:
        lines.append("- No suggested improvements logged in this session.")

    lines.extend(["", "## 11. AI-Related Limitations"])
    lines.extend(f"- {item}" for item in data["ai_related_limitations"])

    lines.extend(["", "## 12. Data Privacy Considerations"])
    lines.extend(f"- {item}" for item in data["data_privacy_considerations"])

    lines.extend(["", "## 13. Human-Review Recommendations"])
    lines.extend(f"- {item}" for item in data["human_review_recommendations"])

    lines.extend(["", "## 14. Conclusion", data["conclusion"], ""])
    return "\n".join(lines)


def generate_json_report(
    document: ProcessedDocument,
    summary: Optional[ValidatedDocumentSummary] = None,
    assessment: Optional[ComplianceAssessmentResult] = None,
    chunk_count: int = 0,
) -> str:
    """Export the full 14-section report payload as formatted JSON."""
    payload = build_report_payload(document, summary, assessment, chunk_count)
    return json.dumps(payload, indent=2, ensure_ascii=False)


def generate_findings_csv(assessment: Optional[ComplianceAssessmentResult]) -> str:
    """Export compliance checklist findings as UTF-8 CSV."""
    output = io.StringIO()
    fieldnames = [
        "criterion_id",
        "category",
        "criterion_title",
        "review_criterion",
        "status",
        "cited_pages",
        "evidence_summary",
        "potential_gap",
        "recommended_action",
        "limitations",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()

    if assessment:
        for finding in assessment.findings:
            writer.writerow(
                {
                    "criterion_id": finding.criterion_id,
                    "category": finding.category,
                    "criterion_title": finding.criterion_title,
                    "review_criterion": finding.review_criterion,
                    "status": finding.status.value,
                    "cited_pages": ", ".join(str(p) for p in finding.cited_pages),
                    "evidence_summary": finding.evidence_summary,
                    "potential_gap": finding.potential_gap,
                    "recommended_action": finding.recommended_action,
                    "limitations": finding.limitations,
                }
            )
    return output.getvalue()


def generate_pdf_report(
    document: ProcessedDocument,
    summary: Optional[ValidatedDocumentSummary] = None,
    assessment: Optional[ComplianceAssessmentResult] = None,
    chunk_count: int = 0,
) -> bytes:
    """Render a clean corporate PDF compliance review report using fpdf2."""
    data = build_report_payload(document, summary, assessment, chunk_count)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def write_heading(text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(20, 44, 78)
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 7, _safe_pdf_text(text), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(30, 35, 45)
        pdf.set_font("Helvetica", "", 10)

    def write_body(text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(35, 40, 50)
        pdf.multi_cell(pdf.epw, 5.5, _safe_pdf_text(text), new_x="LMARGIN", new_y="NEXT")

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(15, 35, 66)
    pdf.multi_cell(pdf.epw, 8, _safe_pdf_text(data["report_title"]), new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(95, 105, 118)
    pdf.cell(pdf.epw, 6, _safe_pdf_text(f"Generated: {data['generated_at']}"), new_x="LMARGIN", new_y="NEXT")

    proc = data["document_processing_details"]
    write_heading("2-3. Document Name & Processing Details")
    write_body(
        f"Document: {data['document_name']} ({proc['document_id']})\n"
        f"Pages: {proc['page_count']} total | {proc['pages_with_text']} with extractable text | "
        f"{proc['total_chunks_indexed']} chunks indexed | {proc['total_words']:,} words"
    )

    write_heading("4. Executive Summary")
    write_body(data["executive_summary"])

    write_heading("5. Scope of Review")
    write_body(data["scope_of_review"])

    write_heading("6. Key Policy Requirements")
    for req in data["key_policy_requirements"]:
        write_body(f"- {req}")

    ck_sum = data["compliance_checklist_assessment"]["summary"]
    write_heading("7. Compliance Checklist Assessment (Document-Review Indicators)")
    write_body(
        f"Total Reviewed: {ck_sum['total_criteria_reviewed']} | "
        f"FOUND: {ck_sum['found']} | PARTIALLY ADDRESSED: {ck_sum['partially_addressed']} | "
        f"NOT FOUND IN PROVIDED DOCUMENT: {ck_sum['not_found_in_provided_document']} | "
        f"UNCLEAR: {ck_sum['unclear']}"
    )

    findings = data["compliance_checklist_assessment"]["findings"]
    if findings:
        for row in findings:
            pdf.ln(1)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(
                pdf.epw,
                5.5,
                _safe_pdf_text(
                    f"[{row['criterion_id']}] {row['category']} — {row['status']} (Pages: {row['pages_display']})"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            write_body(
                f"Evidence: {row['evidence_summary']}\n"
                f"Potential Gap: {row['potential_gap']}\n"
                f"Recommended Action: {row['recommended_action']}"
            )

    write_heading("11. AI-Related Limitations")
    for item in data["ai_related_limitations"]:
        write_body(f"- {item}")

    write_heading("12. Data Privacy Considerations")
    for item in data["data_privacy_considerations"]:
        write_body(f"- {item}")

    write_heading("13. Human-Review Recommendations")
    for item in data["human_review_recommendations"]:
        write_body(f"- {item}")

    write_heading("14. Conclusion")
    write_body(data["conclusion"])

    return bytes(pdf.output())
