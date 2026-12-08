"""Page 1: Overview Dashboard."""

from __future__ import annotations

import streamlit as st

from src.schemas import ComplianceAssessmentResult, ProcessedDocument
from src.ui_helpers import (
    init_session_state,
    render_api_setup_instructions,
    render_kpi_card,
)

init_session_state()

st.title("GenAI-Powered Policy and Compliance Review Assistant")
st.caption(
    "Grounded Retrieval-Augmented Generation (RAG) workbench for corporate policy analysis, "
    "control gap screening, citation verification, and structured compliance reporting."
)

config = st.session_state["app_config"]
doc: ProcessedDocument | None = st.session_state.get("processed_doc")
chunks = st.session_state.get("chunks", [])
checklist = st.session_state.get("checklist", [])
assessment: ComplianceAssessmentResult | None = st.session_state.get("compliance_result")
consent = st.session_state.get("ai_consent_granted", False)

if not config.is_api_key_configured:
    render_api_setup_instructions(config)

if doc is None:
    analysis_status = "Awaiting PDF Upload"
elif assessment is not None:
    analysis_status = "Checklist Assessed"
elif consent and config.is_api_key_configured:
    analysis_status = "Ready for AI Analysis"
else:
    analysis_status = "Indexed Locally"

col1, col2, col3 = st.columns(3)
with col1:
    render_kpi_card(
        "Current Document",
        doc.filename if doc else "None Loaded",
        f"ID: {doc.document_id}" if doc else "Upload or load sample PDF on Page 2",
    )
    render_kpi_card(
        "Review Criteria",
        str(len(checklist)),
        "Configurable internal-control checklist",
    )

with col2:
    render_kpi_card(
        "Total Pages Processed",
        str(doc.page_count if doc else 0),
        f"{doc.pages_with_text} page(s) with text" if doc else "Page-number preservation active",
    )
    render_kpi_card(
        "Criteria Assessed",
        str(assessment.total_criteria if assessment else 0),
        f"{assessment.found_count} found · {assessment.partially_addressed_count} partial" if assessment else "Run assessment on Page 5",
    )

with col3:
    render_kpi_card(
        "Extracted Text Chunks",
        str(len(chunks)),
        "TF-IDF cosine index ready" if chunks else "Pending document extraction",
    )
    render_kpi_card(
        "Document Analysis Status",
        analysis_status,
        f"Model: {config.gemini_model}",
    )

st.markdown("---")
st.subheader("Getting-Started Review Workflow")

step_cols = st.columns(5)
steps = [
    ("Step 1: Ingest", "Upload a policy PDF (or load the synthetic sample policy) on Page 2. Text is extracted locally with page numbers."),
    ("Step 2: Index", "Overlapping chunks are vectorized locally via Scikit-learn TF-IDF with zero cloud persistence."),
    ("Step 3: Consent", "Review privacy disclosures and enable the AI processing consent checkbox in the sidebar."),
    ("Step 4: Analyze", "Generate an executive summary (Page 3), ask grounded questions (Page 4), and run the control checklist (Page 5)."),
    ("Step 5: Verify & Export", "Inspect AI evaluation checks (Page 6) and download Markdown, JSON, CSV, or PDF reports (Page 7)."),
]
for col, (title, body) in zip(step_cols, steps):
    with col:
        st.markdown(f"**{title}**")
        st.caption(body)

st.markdown(
    """
    <div class="advisory-box">
        <strong>Governance & Scope Advisory:</strong> This application assists risk and compliance
        analysts by retrieving relevant policy excerpts and structuring review notes. It does
        <strong>not</strong> constitute legal advice, formal audit certification, or proof of
        operational control effectiveness. Never upload confidential client records or personal data
        without organizational authorization.
    </div>
    """,
    unsafe_allow_html=True,
)
