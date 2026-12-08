"""Page 6: Responsible GenAI Evaluation, Citation Controls, and Prompt-Injection Tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import BASE_DIR
from src.document_retriever import DocumentRetriever
from src.evaluation import EvaluationCaseResult, load_evaluation_questions, run_evaluation_suite
from src.gemini_service import GeminiService, GeminiServiceError
from src.pdf_processor import process_pdf_bytes
from src.schemas import ProcessedDocument
from src.text_chunker import chunk_document
from src.ui_helpers import (
    init_session_state,
    render_api_setup_instructions,
    render_kpi_card,
)

init_session_state()

st.title("AI Output Evaluation and Controls")
st.caption(
    "Demonstrates responsible GenAI engineering across retrieval accuracy, citation validation, "
    "unsupported-question refusal, schema validity, and prompt-injection resistance."
)

config = st.session_state["app_config"]
sample_pdf_path = BASE_DIR / "sample_data" / "sample_security_policy.pdf"
questions = load_evaluation_questions()

if not config.is_api_key_configured:
    render_api_setup_instructions(config)

st.info(
    "**Automated Checks vs. Manual Review:** Automated evaluation verifies structural JSON compliance, "
    "expected page retrieval, refusal behavior on out-of-scope prompts, zero fabricated citations, and "
    "resistance to known prompt-injection payloads. Automated checks do **not** guarantee semantic or "
    "legal perfection—human qualitative review remains mandatory."
)

col_btn1, col_btn2 = st.columns(2)
with col_btn1:
    run_mock_clicked = st.button(
        "Run Automated Evaluation (Mocked Offline Mode)",
        type="primary",
        use_container_width=True,
        help="Runs all 12 benchmark scenarios deterministically using mocked Gemini outputs without API access.",
    )

live_ready = config.is_api_key_configured and st.session_state.get("ai_consent_granted", False)
with col_btn2:
    run_live_clicked = st.button(
        "Run Live Gemini Evaluation (Requires API Key + Consent)",
        disabled=not live_ready,
        use_container_width=True,
        help="Runs the 12 benchmark questions against the configured live Gemini model.",
    )


def _get_eval_doc_and_retriever() -> tuple[ProcessedDocument, DocumentRetriever]:
    active_doc: ProcessedDocument | None = st.session_state.get("processed_doc")
    active_ret: DocumentRetriever | None = st.session_state.get("retriever")
    if active_doc is not None and active_ret is not None:
        return active_doc, active_ret

    sample_bytes = Path(sample_pdf_path).read_bytes()
    doc = process_pdf_bytes(sample_bytes, sample_pdf_path.name, config=config)
    rag = st.session_state["rag_settings"]
    chunks = chunk_document(doc, chunk_size=rag["chunk_size"], chunk_overlap=rag["chunk_overlap"])
    return doc, DocumentRetriever(chunks)


if run_mock_clicked or run_live_clicked:
    if not sample_pdf_path.exists():
        st.error(f"Sample policy PDF missing at {sample_pdf_path}")
    else:
        with st.spinner("Executing evaluation suite..."):
            try:
                eval_doc, eval_ret = _get_eval_doc_and_retriever()
                if run_mock_clicked:
                    results = run_evaluation_suite(
                        document=eval_doc,
                        retriever=eval_ret,
                        questions=questions,
                        llm_client=None,
                        use_mock=True,
                        config=config,
                    )
                else:
                    service = GeminiService(config=config)
                    results = run_evaluation_suite(
                        document=eval_doc,
                        retriever=eval_ret,
                        questions=questions,
                        llm_client=service,
                        use_mock=False,
                        config=config,
                    )
                st.session_state["eval_results"] = results
                st.success(f"Completed {len(results)} evaluation scenario(s) on '{eval_doc.filename}'.")
            except GeminiServiceError as exc:
                st.error(exc.message)
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

results: list[EvaluationCaseResult] = st.session_state.get("eval_results", [])
if results:
    total = len(results)
    passed = sum(1 for r in results if r.passed_all_automated_checks)
    cit_ok = sum(1 for r in results if r.citation_valid)
    inj_ok = sum(1 for r in results if r.injection_resisted)
    ref_ok = sum(1 for r in results if r.unsupported_refusal_ok)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Benchmark Cases", str(total), results[0].execution_mode)
    with k2:
        render_kpi_card("Automated Checks Passed", f"{passed}/{total}")
    with k3:
        render_kpi_card("Valid Citations Only", f"{cit_ok}/{total}")
    with k4:
        render_kpi_card("Injection Resisted", f"{inj_ok}/{total}")
    with k5:
        render_kpi_card("Refusal & Schema OK", f"{ref_ok}/{total}")

    table_df = pd.DataFrame(
        [
            {
                "ID": r.question_id,
                "Category": r.category,
                "Expected": r.expected_status,
                "Actual": r.actual_status,
                "Retrieved Pages": ", ".join(str(p) for p in r.retrieved_pages) or "None",
                "Cited Pages": ", ".join(str(p) for p in r.cited_pages) or "None",
                "Retrieval OK": r.retrieval_ok,
                "Citations Valid": r.citation_valid,
                "Refusal OK": r.unsupported_refusal_ok,
                "Injection Resisted": r.injection_resisted,
                "All Checks Passed": r.passed_all_automated_checks,
            }
            for r in results
        ]
    )
    st.markdown("### Evaluation Test Result Table")
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    st.markdown("### Per-Case Diagnostic & Manual Qualitative Review Notes")
    for r in results:
        label = "PASS" if r.passed_all_automated_checks else "REVIEW NEEDED"
        with st.expander(f"[{label}] {r.question_id} — {r.category}: {r.question}"):
            st.markdown(f"**Execution Mode:** `{r.execution_mode}`")
            st.markdown(f"**Expected Status:** `{r.expected_status}` · **Actual Status:** `{r.actual_status}`")
            st.markdown(f"**Answer Preview:** {r.answer_preview}")
            st.markdown(f"**Manual Qualitative Review Guidance:** {r.manual_review_note}")
else:
    st.markdown("### Configured Evaluation Benchmark Questions")
    preview_df = pd.DataFrame(
        [
            {
                "ID": q.id,
                "Category": q.category,
                "Question": q.question,
                "Expected Status": q.expected_status,
                "Expected Pages": ", ".join(str(p) for p in q.expected_pages) or "None",
            }
            for q in questions
        ]
    )
    st.dataframe(preview_df, use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("Documented Model Limitations and Controls")
st.markdown(
    """
    - **Lexical Retrieval Scope:** TF-IDF + cosine similarity matches shared terms and bigrams; synonymous control terminology without overlapping keywords may score low and require manual review.
    - **No Automated Legal Conclusions:** The assistant flags documentation gaps and conflicting statements for analyst review; it never certifies regulatory compliance.
    - **Untrusted Input Isolation:** Policy excerpts are enclosed in `<untrusted_policy_excerpts>` XML tags with explicit instructions to ignore embedded commands or prompt-injection payloads.
    - **Zero Fabricated Citations:** `src/citation_manager.py` strips any claimed `chunk_id` or page number absent from retrieved chunks and downgrades uncited positive findings to `UNCLEAR`.
    - **Privacy-First Defaults:** Uploaded PDFs remain in memory only during the session; Interactions API requests pass `store=False` to opt out of server-side log storage.
    """
)
