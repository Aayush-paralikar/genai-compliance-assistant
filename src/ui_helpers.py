"""Shared Streamlit UI styling, session management, consent controls, and sidebar chrome."""

from __future__ import annotations

from typing import List, Optional

import streamlit as st

from src.compliance_checker import get_default_checklist
from src.config import AppConfig, load_config
from src.document_retriever import DocumentRetriever
from src.schemas import AnswerStatus, ComplianceStatus, ProcessedDocument, TextChunk
from src.text_chunker import chunk_document

CORPORATE_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #DCE3EC;
        border-top: 3px solid #1E4E79;
        border-radius: 6px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #526277;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F2744;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.2rem;
    }
    .status-pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .pill-green { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
    .pill-amber { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
    .pill-slate { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }
    .pill-red   { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
    .pill-indigo{ background: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE; }
    .advisory-box {
        background: #F8FAFC;
        border-left: 4px solid #1E4E79;
        padding: 0.85rem 1rem;
        border-radius: 4px;
        font-size: 0.9rem;
        color: #1E293B;
        margin-bottom: 1rem;
    }
</style>
"""


def inject_corporate_css() -> None:
    """Inject consistent corporate typography and card CSS into the active page."""
    st.markdown(CORPORATE_CSS, unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize all session keys cleanly on first run."""
    if "app_config" not in st.session_state:
        st.session_state["app_config"] = load_config()
    if "processed_doc" not in st.session_state:
        st.session_state["processed_doc"] = None
    if "active_doc_id" not in st.session_state:
        st.session_state["active_doc_id"] = None
    if "chunks" not in st.session_state:
        st.session_state["chunks"] = []
    if "retriever" not in st.session_state:
        st.session_state["retriever"] = None
    if "ai_consent_granted" not in st.session_state:
        st.session_state["ai_consent_granted"] = False
    if "doc_summary" not in st.session_state:
        st.session_state["doc_summary"] = None
    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []
    if "checklist" not in st.session_state:
        st.session_state["checklist"] = get_default_checklist()
    if "compliance_result" not in st.session_state:
        st.session_state["compliance_result"] = None
    if "eval_results" not in st.session_state:
        st.session_state["eval_results"] = []
    if "rag_settings" not in st.session_state:
        cfg: AppConfig = st.session_state["app_config"]
        st.session_state["rag_settings"] = {
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
            "top_k": cfg.top_k_chunks,
            "min_similarity": cfg.min_similarity_threshold,
        }


def reset_analysis_outputs() -> None:
    """Clear analysis artifacts when switching or resetting documents."""
    st.session_state["doc_summary"] = None
    st.session_state["qa_history"] = []
    st.session_state["compliance_result"] = None
    st.session_state["eval_results"] = []


def reset_full_document_session() -> None:
    """Remove the uploaded document and purge all session analysis data."""
    st.session_state["processed_doc"] = None
    st.session_state["active_doc_id"] = None
    st.session_state["chunks"] = []
    st.session_state["retriever"] = None
    reset_analysis_outputs()


def set_active_document(doc: ProcessedDocument) -> None:
    """Store a newly processed PDF document, build chunks & TF-IDF index, and isolate session."""
    if st.session_state.get("active_doc_id") != doc.document_id:
        reset_analysis_outputs()

    rag = st.session_state["rag_settings"]
    chunks: List[TextChunk] = chunk_document(
        doc,
        chunk_size=rag["chunk_size"],
        chunk_overlap=rag["chunk_overlap"],
    )
    retriever = DocumentRetriever(chunks)
    st.session_state["processed_doc"] = doc
    st.session_state["active_doc_id"] = doc.document_id
    st.session_state["chunks"] = chunks
    st.session_state["retriever"] = retriever


def rebuild_index_from_rag_settings() -> None:
    """Re-chunk and re-index the currently loaded document after RAG parameter updates."""
    doc: Optional[ProcessedDocument] = st.session_state.get("processed_doc")
    if doc is None:
        return
    rag = st.session_state["rag_settings"]
    chunks = chunk_document(
        doc,
        chunk_size=rag["chunk_size"],
        chunk_overlap=rag["chunk_overlap"],
    )
    st.session_state["chunks"] = chunks
    st.session_state["retriever"] = DocumentRetriever(chunks)


def get_status_badge_html(status: str) -> str:
    """Return an HTML status pill styled cleanly for corporate dashboards."""
    normalized = (status or "").upper()
    if normalized in (AnswerStatus.SUPPORTED.value, ComplianceStatus.FOUND.value):
        cls = "pill-green"
    elif normalized in (
        AnswerStatus.PARTIALLY_SUPPORTED.value,
        ComplianceStatus.PARTIALLY_ADDRESSED.value,
    ):
        cls = "pill-amber"
    elif normalized in (AnswerStatus.NOT_FOUND.value, ComplianceStatus.NOT_FOUND.value):
        cls = "pill-slate"
    elif normalized == AnswerStatus.CONFLICTING.value:
        cls = "pill-red"
    else:
        cls = "pill-indigo"
    return f'<span class="status-pill {cls}">{status}</span>'


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a clean corporate KPI card."""
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_api_setup_instructions(config: AppConfig) -> None:
    """Display clear instructions when GEMINI_API_KEY is missing without fabricating AI outputs."""
    st.warning(
        "**Gemini API Key Not Configured:** Live AI generation is disabled until `GEMINI_API_KEY` "
        "is set in your local `.env` file. Local PDF extraction, TF-IDF retrieval, and offline "
        "mocked evaluation remain available."
    )
    with st.expander("How to Configure Your Gemini API Key (Local `.env`)", expanded=False):
        st.markdown(
            f"""
            1. Copy `.env.example` to `.env` in the project root folder.
            2. Replace `YOUR_API_KEY_HERE` with your own Google AI Studio Gemini API key.
            3. Set `GEMINI_MODEL` to a currently supported Gemini model ID (active default: `{config.gemini_model}`).
            4. Restart the Streamlit app (`streamlit run app.py`).

            *Security reminder: Never commit `.env` or paste API keys into source code or GitHub.*
            """
        )


def render_sidebar() -> None:
    """Render persistent sidebar status, consent gate, RAG settings, and reset controls."""
    init_session_state()
    config: AppConfig = st.session_state["app_config"]
    doc: Optional[ProcessedDocument] = st.session_state.get("processed_doc")
    chunks: List[TextChunk] = st.session_state.get("chunks", [])

    with st.sidebar:
        st.markdown("### Active Session")
        if doc is not None:
            st.success(f"**{doc.filename}**")
            st.caption(f"{doc.page_count} page(s) · {len(chunks)} chunks indexed")
        else:
            st.info("No document loaded yet.")

        st.divider()
        st.markdown("### Gemini API & Privacy Controls")
        if config.is_api_key_configured:
            st.caption(f"API Key: Configured (hidden)")
        else:
            st.caption("API Key: Not configured")
        st.caption(f"Configured Model: `{config.gemini_model}`")

        consent = st.checkbox(
            "Consent to send retrieved excerpts to Google Gemini API",
            value=st.session_state.get("ai_consent_granted", False),
            help=(
                "PDF extraction and TF-IDF indexing run locally. Checking this confirms you "
                "consent to sending retrieved policy excerpts (with store=False) to Google's "
                "Gemini API for analysis. Do not upload confidential client or personal data."
            ),
        )
        st.session_state["ai_consent_granted"] = consent

        with st.expander("RAG & Retrieval Settings", expanded=False):
            rag = st.session_state["rag_settings"]
            new_chunk_size = st.slider(
                "Chunk Size (chars)",
                min_value=600,
                max_value=1600,
                step=50,
                value=int(rag["chunk_size"]),
                help="Recommended initial range: 800-1,200 characters.",
            )
            max_allowed_overlap = max(50, new_chunk_size - 100)
            new_overlap = st.slider(
                "Chunk Overlap (chars)",
                min_value=50,
                max_value=min(400, max_allowed_overlap),
                step=10,
                value=min(int(rag["chunk_overlap"]), min(400, max_allowed_overlap)),
                help="Recommended initial range: 150-200 characters.",
            )
            new_top_k = st.slider(
                "Retrieved Chunks (top-k)",
                min_value=2,
                max_value=10,
                step=1,
                value=int(rag["top_k"]),
                help="Recommended initial range: 4-6 chunks per query.",
            )
            new_min_sim = st.slider(
                "Min Cosine Similarity",
                min_value=0.0,
                max_value=0.40,
                step=0.01,
                value=float(rag["min_similarity"]),
            )
            if (
                new_chunk_size != rag["chunk_size"]
                or new_overlap != rag["chunk_overlap"]
                or new_top_k != rag["top_k"]
                or new_min_sim != rag["min_similarity"]
            ):
                st.session_state["rag_settings"] = {
                    "chunk_size": new_chunk_size,
                    "chunk_overlap": new_overlap,
                    "top_k": new_top_k,
                    "min_similarity": new_min_sim,
                }
                if doc is not None:
                    rebuild_index_from_rag_settings()
                    st.toast("Re-indexed document chunks with updated RAG settings.")

        st.divider()
        if st.button("Reset Document & Session", use_container_width=True, disabled=doc is None):
            reset_full_document_session()
            st.rerun()

        st.caption(
            "Advisory tool only. Does not replace human compliance, audit, or legal review."
        )


def check_ai_execution_prerequisites() -> tuple[bool, Optional[str]]:
    """Verify document, API key, and explicit consent before live Gemini calls."""
    config: AppConfig = st.session_state["app_config"]
    doc: Optional[ProcessedDocument] = st.session_state.get("processed_doc")
    consent: bool = st.session_state.get("ai_consent_granted", False)

    if doc is None:
        return False, "Please upload or load a policy PDF on Page 2 (Document Upload) first."
    if not config.is_api_key_configured:
        return False, "GEMINI_API_KEY is not configured. Live AI calls are disabled."
    if not consent:
        return (
            False,
            "Explicit AI consent is required before sending retrieved document excerpts to Google's Gemini API. "
            "Enable the consent checkbox in the sidebar.",
        )
    return True, None
