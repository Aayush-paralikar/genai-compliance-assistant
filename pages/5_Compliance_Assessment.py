"""Page 5: Configurable Control Checklist and Compliance Gap Assessment."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.compliance_checker import get_default_checklist, run_compliance_assessment
from src.document_retriever import DocumentRetriever
from src.gemini_service import GeminiService, GeminiServiceError
from src.schemas import (
    ComplianceAssessmentResult,
    ComplianceStatus,
    ControlCriterion,
    ProcessedDocument,
)
from src.ui_helpers import (
    check_ai_execution_prerequisites,
    get_status_badge_html,
    init_session_state,
    render_api_setup_instructions,
    render_kpi_card,
)

init_session_state()

st.title("Compliance and Internal Controls Assessment")
st.caption(
    "Evaluates retrieved policy evidence against configurable general control review criteria. "
    "Results represent document-review indicators only—not legal compliance scores or audit certifications."
)

config = st.session_state["app_config"]
doc: ProcessedDocument | None = st.session_state.get("processed_doc")
retriever: DocumentRetriever | None = st.session_state.get("retriever")
checklist: list[ControlCriterion] = st.session_state.get("checklist", [])

if not config.is_api_key_configured:
    render_api_setup_instructions(config)

ready, reason = check_ai_execution_prerequisites()
if not ready and reason:
    st.info(reason)

with st.expander("Configure Control Review Checklist (14 Default + Custom Criteria)", expanded=False):
    chk_df = pd.DataFrame(
        [
            {
                "ID": c.criterion_id,
                "Category": c.category,
                "Title": c.title,
                "Description": c.description,
                "Keywords": ", ".join(c.keywords),
                "Custom": "Yes" if c.is_custom else "No",
            }
            for c in checklist
        ]
    )
    st.dataframe(chk_df, use_container_width=True, hide_index=True)

    tab_add, tab_edit = st.tabs(["Add Custom Criterion", "Edit Existing Criterion"])
    with tab_add:
        with st.form("add_criterion_form", clear_on_submit=True):
            c_cat = st.text_input("Control Category", placeholder="e.g., Endpoint Security")
            c_title = st.text_input("Criterion Title", placeholder="e.g., Full Disk Encryption & MDM")
            c_desc = st.text_area(
                "Review Criterion Question",
                placeholder="Does the policy require full-disk encryption and mobile device management on endpoints?",
            )
            c_kw = st.text_input(
                "Retrieval Keywords (comma-separated)",
                placeholder="disk encryption, bitlocker, filevault, mdm, laptop",
            )
            if st.form_submit_button("Add Criterion to Checklist"):
                if not c_cat.strip() or not c_title.strip() or not c_desc.strip():
                    st.error("Category, Title, and Review Criterion Question are required.")
                else:
                    new_id = f"CTL-{len(checklist) + 1:02d}"
                    keywords = [k.strip() for k in c_kw.split(",") if k.strip()]
                    checklist.append(
                        ControlCriterion(
                            criterion_id=new_id,
                            category=c_cat.strip(),
                            title=c_title.strip(),
                            description=c_desc.strip(),
                            keywords=keywords,
                            is_custom=True,
                        )
                    )
                    st.session_state["checklist"] = checklist
                    st.success(f"Added custom criterion {new_id}: {c_title.strip()}")
                    st.rerun()

    with tab_edit:
        if checklist:
            edit_idx = st.selectbox(
                "Select Criterion to Edit",
                options=list(range(len(checklist))),
                format_func=lambda i: f"{checklist[i].criterion_id} — {checklist[i].category}: {checklist[i].title}",
            )
            target = checklist[edit_idx]
            with st.form("edit_criterion_form"):
                e_title = st.text_input("Title", value=target.title)
                e_desc = st.text_area("Review Criterion", value=target.description)
                e_kw = st.text_input("Keywords (comma-separated)", value=", ".join(target.keywords))
                if st.form_submit_button("Save Criterion Changes"):
                    checklist[edit_idx] = ControlCriterion(
                        criterion_id=target.criterion_id,
                        category=target.category,
                        title=e_title.strip() or target.title,
                        description=e_desc.strip() or target.description,
                        keywords=[k.strip() for k in e_kw.split(",") if k.strip()],
                        is_custom=target.is_custom,
                    )
                    st.session_state["checklist"] = checklist
                    st.success(f"Updated {target.criterion_id}.")
                    st.rerun()

    if st.button("Reset Checklist to Default 14 Criteria"):
        st.session_state["checklist"] = get_default_checklist()
        st.success("Checklist restored to default 14 review criteria.")
        st.rerun()

run_col, warn_col = st.columns([1, 2])
with run_col:
    run_clicked = st.button(
        "Run Compliance Checklist Review",
        type="primary",
        disabled=not ready or not checklist,
        use_container_width=True,
    )
with warn_col:
    st.caption(
        "Criteria with zero matching TF-IDF chunks are marked `NOT FOUND IN PROVIDED DOCUMENT` locally "
        "without consuming Gemini API calls."
    )

if run_clicked and doc is not None and retriever is not None:
    progress_bar = st.progress(0.0, text="Starting checklist review...")
    try:
        service = GeminiService(config=config)

        def _on_progress(idx: int, total: int, crit: ControlCriterion) -> None:
            pct = (idx / total) if total else 0.0
            progress_bar.progress(
                pct,
                text=f"Evaluating {idx + 1}/{total}: {crit.criterion_id} ({crit.category})...",
            )

        assessment = run_compliance_assessment(
            document=doc,
            criteria=checklist,
            retriever=retriever,
            llm_client=service,
            config=config,
            progress_callback=_on_progress,
        )
        progress_bar.progress(1.0, text="Compliance checklist review complete.")
        st.session_state["compliance_result"] = assessment
        st.success("Completed compliance checklist review.")
    except GeminiServiceError as exc:
        progress_bar.empty()
        st.error(exc.message)
    except Exception as exc:
        progress_bar.empty()
        st.error(f"Unexpected error during compliance review: {exc}")

assessment: ComplianceAssessmentResult | None = st.session_state.get("compliance_result")
if assessment is None:
    st.caption("Run the compliance checklist above to view document-review findings and gap indicators.")
    st.stop()

st.markdown("---")
st.subheader("Document-Review Summary (Not a Legal Compliance Score)")
st.info(assessment.disclaimer)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Criteria Reviewed", str(assessment.total_criteria))
with k2:
    render_kpi_card("FOUND", str(assessment.found_count))
with k3:
    render_kpi_card("PARTIALLY ADDRESSED", str(assessment.partially_addressed_count))
with k4:
    render_kpi_card("NOT FOUND IN DOC", str(assessment.not_found_count))
with k5:
    render_kpi_card("UNCLEAR", str(assessment.unclear_count))

chart_df = pd.DataFrame(
    {
        "Assessment Status": [
            "FOUND",
            "PARTIALLY ADDRESSED",
            "NOT FOUND IN PROVIDED DOCUMENT",
            "UNCLEAR",
        ],
        "Count": [
            assessment.found_count,
            assessment.partially_addressed_count,
            assessment.not_found_count,
            assessment.unclear_count,
        ],
    }
).set_index("Assessment Status")
st.bar_chart(chart_df, height=240)

st.markdown("### Detailed Control Findings")
f_col1, f_col2 = st.columns(2)
all_statuses = [s.value for s in ComplianceStatus]
all_categories = sorted({f.category for f in assessment.findings})

with f_col1:
    selected_statuses = st.multiselect(
        "Filter by Assessment Status",
        options=all_statuses,
        default=all_statuses,
    )
with f_col2:
    selected_categories = st.multiselect(
        "Filter by Control Category",
        options=all_categories,
        default=all_categories,
    )

filtered_findings = [
    f
    for f in assessment.findings
    if f.status.value in selected_statuses and f.category in selected_categories
]

summary_table = pd.DataFrame(
    [
        {
            "ID": f.criterion_id,
            "Category": f.category,
            "Criterion": f.criterion_title,
            "Status": f.status.value,
            "Pages": ", ".join(f"p.{p}" for p in f.cited_pages) if f.cited_pages else "None",
            "Potential Gap": f.potential_gap,
        }
        for f in filtered_findings
    ]
)
st.dataframe(summary_table, use_container_width=True, hide_index=True)

for finding in filtered_findings:
    with st.container(border=True):
        top_a, top_b = st.columns([3, 1])
        with top_a:
            st.markdown(f"**{finding.criterion_id} · {finding.category} — {finding.criterion_title}**")
            st.caption(finding.review_criterion)
        with top_b:
            st.markdown(get_status_badge_html(finding.status.value), unsafe_allow_html=True)
            pages_label = ", ".join(f"p.{p}" for p in finding.cited_pages) if finding.cited_pages else "None"
            st.caption(f"Pages: {pages_label}")

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Evidence Summary**")
            st.write(finding.evidence_summary)
            st.markdown("**Potential Documentation Gap**")
            st.write(finding.potential_gap)
        with d2:
            st.markdown("**Recommended Follow-Up Action**")
            st.write(finding.recommended_action)
            st.markdown("**Limitations**")
            st.caption(finding.limitations)

        if finding.supporting_excerpts:
            st.markdown("**Verified Supporting Excerpts**")
            for ex in finding.supporting_excerpts:
                st.markdown(f"> {ex}")

        if finding.validation_warnings:
            for warn in finding.validation_warnings:
                st.warning(warn)

        with st.expander(f"Retrieved Evidence ({len(finding.retrieved_chunks)} chunk(s))"):
            if not finding.retrieved_chunks:
                st.caption("No chunks cleared the similarity threshold for this criterion.")
            for rc in finding.retrieved_chunks:
                st.markdown(
                    f"**Rank {rc.rank}** · Page {rc.chunk.page_number} · `{rc.chunk.chunk_id}` "
                    f"(similarity: `{rc.similarity_score:.4f}`)"
                )
                st.text(rc.chunk.text)
