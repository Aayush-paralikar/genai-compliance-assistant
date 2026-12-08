"""Page 3: AI-Powered Executive Document Summarization."""

from __future__ import annotations

import streamlit as st

from src.document_retriever import DocumentRetriever
from src.document_summarizer import generate_document_summary, summary_to_markdown
from src.gemini_service import GeminiService, GeminiServiceError
from src.schemas import ProcessedDocument, ValidatedDocumentSummary
from src.ui_helpers import (
    check_ai_execution_prerequisites,
    init_session_state,
    render_api_setup_instructions,
)

init_session_state()

st.title("AI Document Summary")
st.caption(
    "Generates a structured executive policy summary grounded strictly in representative "
    "retrieved excerpts with verifiable page references."
)

config = st.session_state["app_config"]
doc: ProcessedDocument | None = st.session_state.get("processed_doc")
retriever: DocumentRetriever | None = st.session_state.get("retriever")

if not config.is_api_key_configured:
    render_api_setup_instructions(config)

ready, reason = check_ai_execution_prerequisites()
if not ready and reason:
    st.info(reason)

if doc is not None and retriever is not None:
    btn_disabled = not ready
    if st.button(
        "Generate Executive Policy Summary",
        type="primary",
        disabled=btn_disabled,
        help="Retrieves representative chunks across pages and sends only those excerpts to Gemini.",
    ):
        with st.spinner("Retrieving representative policy sections and calling Gemini API..."):
            try:
                service = GeminiService(config=config)
                summary = generate_document_summary(
                    document=doc,
                    retriever=retriever,
                    llm_client=service,
                    config=config,
                )
                st.session_state["doc_summary"] = summary
                st.success("Executive summary generated and validated.")
            except GeminiServiceError as exc:
                st.error(exc.message)
            except Exception as exc:
                st.error(f"Unexpected error during summarization: {exc}")

summary: ValidatedDocumentSummary | None = st.session_state.get("doc_summary")
if summary is None:
    st.caption("No summary generated yet for the active document.")
    st.stop()

st.markdown("---")
st.subheader(summary.document_title)
st.caption(
    f"Source: {summary.source_filename} · Model: {summary.model_used or 'N/A'} · Generated: {summary.created_at}"
)

if summary.validation_warnings:
    for warn in summary.validation_warnings:
        st.warning(warn)

col_a, col_b = st.columns(2)
with col_a:
    st.markdown("#### Document Purpose")
    st.write(summary.document_purpose)

    st.markdown("#### Key Policy Requirements")
    if summary.key_policy_requirements:
        for item in summary.key_policy_requirements:
            st.markdown(f"- {item}")
    else:
        st.caption("Not specified in retrieved excerpts.")

    st.markdown("#### Main Control Activities")
    if summary.main_control_activities:
        for item in summary.main_control_activities:
            st.markdown(f"- {item}")
    else:
        st.caption("Not specified in retrieved excerpts.")

with col_b:
    st.markdown("#### Scope")
    st.write(summary.scope)

    st.markdown("#### Important Responsibilities")
    if summary.important_responsibilities:
        for item in summary.important_responsibilities:
            st.markdown(f"- {item}")
    else:
        st.caption("Not specified in retrieved excerpts.")

    st.markdown("#### Important Dates & Observations")
    if summary.important_dates:
        for item in summary.important_dates:
            st.markdown(f"- **Date/Cycle:** {item}")
    if summary.exceptions_and_limitations:
        for item in summary.exceptions_and_limitations:
            st.markdown(f"- **Exception/Limitation:** {item}")
    if not summary.important_dates and not summary.exceptions_and_limitations:
        st.caption("No dates or exceptions specified in retrieved excerpts.")

st.markdown("#### Validated Source References")
if summary.validated_references:
    for ref in summary.validated_references:
        with st.expander(f"{ref.source_filename} — Page {ref.page_number} ({ref.chunk_id})"):
            st.write(ref.excerpt)
else:
    st.info("No validated chunk citations were attached to this summary.")

st.info(summary.disclaimer)

md_summary = summary_to_markdown(summary)
st.download_button(
    "Download Summary (Markdown)",
    data=md_summary,
    file_name=f"{doc.filename.rsplit('.', 1)[0] if doc else 'policy'}_summary.md",
    mime="text/markdown",
)
