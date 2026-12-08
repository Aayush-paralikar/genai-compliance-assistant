"""Page 7: Structured Compliance Reports and Multi-Format Exports."""

from __future__ import annotations

import streamlit as st

from src.document_summarizer import summary_to_markdown
from src.report_generator import (
    generate_findings_csv,
    generate_json_report,
    generate_markdown_report,
    generate_pdf_report,
)
from src.schemas import (
    ComplianceAssessmentResult,
    ProcessedDocument,
    ValidatedDocumentSummary,
)
from src.ui_helpers import init_session_state, render_kpi_card

init_session_state()

st.title("Compliance Reports and Exports")
st.caption(
    "Generate and download structured document review workpapers grounded strictly in actual "
    "session extraction, summary, and compliance checklist outputs."
)

doc: ProcessedDocument | None = st.session_state.get("processed_doc")
chunks = st.session_state.get("chunks", [])
summary: ValidatedDocumentSummary | None = st.session_state.get("doc_summary")
assessment: ComplianceAssessmentResult | None = st.session_state.get("compliance_result")

if doc is None:
    st.info("Please upload or load a policy PDF on Page 2 (Document Upload) before generating reports.")
    st.stop()

base_name = doc.filename.rsplit(".", 1)[0]

c1, c2, c3 = st.columns(3)
with c1:
    render_kpi_card("Document Loaded", doc.filename, f"{doc.page_count} page(s), {len(chunks)} chunks")
with c2:
    render_kpi_card(
        "Executive Summary",
        "Generated" if summary else "Not Generated",
        "Included in report" if summary else "Optional — generate on Page 3",
    )
with c3:
    render_kpi_card(
        "Checklist Assessment",
        f"{assessment.total_criteria} Criteria" if assessment else "Not Run",
        "Findings included" if assessment else "Optional — run on Page 5",
    )

st.markdown("### Download Report Exports")

md_report = generate_markdown_report(doc, summary, assessment, chunk_count=len(chunks))
json_report = generate_json_report(doc, summary, assessment, chunk_count=len(chunks))
csv_findings = generate_findings_csv(assessment)
pdf_bytes = generate_pdf_report(doc, summary, assessment, chunk_count=len(chunks))

d1, d2, d3, d4, d5 = st.columns(5)
with d1:
    st.download_button(
        "Markdown Report (.md)",
        data=md_report,
        file_name=f"{base_name}_compliance_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
with d2:
    st.download_button(
        "JSON Report (.json)",
        data=json_report,
        file_name=f"{base_name}_compliance_report.json",
        mime="application/json",
        use_container_width=True,
    )
with d3:
    st.download_button(
        "Findings CSV (.csv)",
        data=csv_findings,
        file_name=f"{base_name}_compliance_findings.csv",
        mime="text/csv",
        disabled=assessment is None,
        use_container_width=True,
    )
with d4:
    st.download_button(
        "Executive PDF (.pdf)",
        data=pdf_bytes,
        file_name=f"{base_name}_compliance_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
with d5:
    summary_md = summary_to_markdown(summary) if summary else ""
    st.download_button(
        "Summary Only (.md)",
        data=summary_md,
        file_name=f"{base_name}_executive_summary.md",
        mime="text/markdown",
        disabled=summary is None,
        use_container_width=True,
    )

st.markdown("---")
st.subheader("Structured Report Preview (14 Sections)")
st.markdown(md_report)
