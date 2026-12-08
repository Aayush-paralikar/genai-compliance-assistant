"""End-to-end UI smoke tests for Streamlit entrypoint and all 7 pages."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR


def test_app_entrypoint_renders_navigation_and_overview_without_errors() -> None:
    at = AppTest.from_file(str(BASE_DIR / "app.py")).run(timeout=20)
    assert not at.exception


def test_all_seven_pages_render_and_execute_core_workflows() -> None:
    # Page 1: Overview Dashboard
    at_overview = AppTest.from_file(str(BASE_DIR / "pages" / "1_Overview.py")).run(timeout=15)
    assert not at_overview.exception

    # Page 2: Upload & Sample Policy Loading
    at_upload = AppTest.from_file(str(BASE_DIR / "pages" / "2_Document_Upload.py")).run(timeout=15)
    assert not at_upload.exception
    load_btn = next(b for b in at_upload.button if "Load Synthetic Sample Policy" in b.label)
    load_btn.click().run(timeout=15)
    assert not at_upload.exception
    doc = at_upload.session_state["processed_doc"]
    chunks = at_upload.session_state["chunks"]
    retriever = at_upload.session_state["retriever"]
    assert doc.filename == "sample_security_policy.pdf"
    assert doc.page_count == 6
    assert len(chunks) >= 6

    # Page 3: AI Document Summary (verifies graceful disabled state when key missing)
    at_summary = AppTest.from_file(str(BASE_DIR / "pages" / "3_Document_Summary.py"))
    at_summary.session_state["processed_doc"] = doc
    at_summary.session_state["chunks"] = chunks
    at_summary.session_state["retriever"] = retriever
    at_summary.run(timeout=15)
    assert not at_summary.exception

    # Page 4: Ask Your Document
    at_qa = AppTest.from_file(str(BASE_DIR / "pages" / "4_Ask_Your_Document.py"))
    at_qa.session_state["processed_doc"] = doc
    at_qa.session_state["chunks"] = chunks
    at_qa.session_state["retriever"] = retriever
    at_qa.run(timeout=15)
    assert not at_qa.exception

    # Page 5: Compliance Assessment (render + reset checklist)
    at_comp = AppTest.from_file(str(BASE_DIR / "pages" / "5_Compliance_Assessment.py"))
    at_comp.session_state["processed_doc"] = doc
    at_comp.session_state["chunks"] = chunks
    at_comp.session_state["retriever"] = retriever
    at_comp.run(timeout=15)
    assert not at_comp.exception
    assert len(at_comp.session_state["checklist"]) == 14

    # Page 6: AI Evaluation & Controls (run offline mocked evaluation suite)
    at_eval = AppTest.from_file(str(BASE_DIR / "pages" / "6_AI_Evaluation.py")).run(timeout=15)
    assert not at_eval.exception
    eval_btn = next(b for b in at_eval.button if "Mocked Offline Mode" in b.label)
    eval_btn.click().run(timeout=15)
    assert not at_eval.exception
    assert len(at_eval.session_state["eval_results"]) == 12
    assert all(r.passed_all_automated_checks for r in at_eval.session_state["eval_results"])

    # Page 7: Reports & Exports
    at_reports = AppTest.from_file(str(BASE_DIR / "pages" / "7_Reports.py"))
    at_reports.session_state["processed_doc"] = doc
    at_reports.session_state["chunks"] = chunks
    at_reports.run(timeout=15)
    assert not at_reports.exception
