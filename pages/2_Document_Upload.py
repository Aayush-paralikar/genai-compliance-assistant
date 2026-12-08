"""Page 2: Document Upload, Validation, and Page-Level Extraction Inspector."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import BASE_DIR
from src.pdf_processor import PDFProcessingError, process_pdf_bytes
from src.schemas import ProcessedDocument
from src.ui_helpers import (
    init_session_state,
    render_kpi_card,
    reset_full_document_session,
    set_active_document,
)

init_session_state()

st.title("Document Upload and Extraction Overview")
st.caption(
    "All PDF validation, text extraction, and TF-IDF indexing execute locally in memory. "
    "Uploaded PDFs are not saved permanently by default."
)

st.info(
    "**Privacy Notice:** Do not upload confidential client documents, personal data (PII), "
    "or sensitive employer information during demonstrations. Use the built-in synthetic sample policy "
    "or sanitized demonstration documents."
)

config = st.session_state["app_config"]
sample_pdf_path = BASE_DIR / "sample_data" / "sample_security_policy.pdf"

up_col, demo_col = st.columns([2, 1])

with up_col:
    uploaded_file = st.file_uploader(
        f"Upload Policy PDF (Max {config.max_upload_mb} MB, Max {config.max_pages} pages)",
        type=["pdf"],
        accept_multiple_files=False,
        help="Supported format: text-based PDF (.pdf). Scanned image-only PDFs require OCR before upload.",
    )
    if uploaded_file is not None:
        current_doc: ProcessedDocument | None = st.session_state.get("processed_doc")
        file_bytes = uploaded_file.getvalue()
        if st.button("Process Uploaded PDF", type="primary"):
            try:
                processed = process_pdf_bytes(file_bytes, uploaded_file.name, config=config)
                set_active_document(processed)
                st.success(
                    f"Successfully extracted {processed.page_count} page(s) and indexed "
                    f"{len(st.session_state['chunks'])} text chunks."
                )
                st.rerun()
            except PDFProcessingError as exc:
                st.error(f"PDF Validation / Extraction Error: {exc}")

with demo_col:
    st.markdown("**Portfolio Demonstration Document**")
    st.caption(
        "Load the included synthetic 6-page *Enterprise Information Security & Data Privacy Policy* "
        "(contains deliberate gaps, conflicts, and an untrusted prompt-injection test block)."
    )
    if st.button("Load Synthetic Sample Policy", use_container_width=True):
        if not sample_pdf_path.exists():
            st.error(f"Sample PDF not found at {sample_pdf_path}")
        else:
            try:
                sample_bytes = Path(sample_pdf_path).read_bytes()
                processed = process_pdf_bytes(sample_bytes, sample_pdf_path.name, config=config)
                set_active_document(processed)
                st.success("Loaded and indexed synthetic demonstration policy.")
                st.rerun()
            except PDFProcessingError as exc:
                st.error(f"Failed to load sample PDF: {exc}")

doc: ProcessedDocument | None = st.session_state.get("processed_doc")
chunks = st.session_state.get("chunks", [])

if doc is None:
    st.markdown("---")
    st.caption("Upload a policy PDF above or load the synthetic sample policy to inspect extracted text and chunks.")
    st.stop()

st.markdown("---")
head_left, head_right = st.columns([3, 1])
with head_left:
    st.subheader(f"Active Document: {doc.filename}")
with head_right:
    if st.button("Remove Current Document", use_container_width=True):
        reset_full_document_session()
        st.rerun()

if doc.warnings:
    for warning in doc.warnings:
        st.warning(warning)

m1, m2, m3, m4 = st.columns(4)
with m1:
    render_kpi_card("Pages", str(doc.page_count), f"{doc.pages_with_text} extractable")
with m2:
    render_kpi_card("File Size", f"{doc.file_size_bytes / 1024:.1f} KB", f"ID: {doc.document_id}")
with m3:
    render_kpi_card("Extracted Volume", f"{doc.total_words:,} words", f"{doc.total_characters:,} characters")
with m4:
    render_kpi_card("Indexed Chunks", str(len(chunks)), "Page-grounded RAG chunks")

page_rows = [
    {
        "Page": p.page_number,
        "Characters": p.char_count,
        "Words": p.word_count,
        "Images Detected": p.image_count,
        "Extractable Text": "Yes" if p.has_extractable_text else "No",
        "OCR Warning": "Yes (Needs OCR)" if p.ocr_warning else "No",
    }
    for p in doc.pages
]
st.markdown("#### Page-Level Extraction Statistics")
st.dataframe(pd.DataFrame(page_rows), use_container_width=True, hide_index=True)

st.markdown("#### Inspect Page Content & Chunks")
selected_page_num = st.selectbox(
    "Select PDF Page Number",
    options=[p.page_number for p in doc.pages],
    format_func=lambda n: f"Page {n}",
)
page_obj = next(p for p in doc.pages if p.page_number == selected_page_num)

tab_text, tab_chunks = st.tabs(["Extracted Page Text", "Generated Chunks for This Page"])
with tab_text:
    if page_obj.has_extractable_text:
        st.text_area(
            f"Cleaned Text — Page {page_obj.page_number}",
            value=page_obj.text,
            height=300,
            disabled=True,
        )
    else:
        st.warning(
            f"Page {page_obj.page_number} contains no extractable text. "
            "If this page is a scanned image, run OCR before uploading."
        )

with tab_chunks:
    page_chunks = [c for c in chunks if c.page_number == selected_page_num]
    if not page_chunks:
        st.info("No text chunks were generated for this page.")
    else:
        for ch in page_chunks:
            with st.expander(
                f"{ch.chunk_id} | Page {ch.page_number} | chars {ch.char_start}-{ch.char_end} ({len(ch.text)} chars)"
            ):
                st.write(ch.text)
