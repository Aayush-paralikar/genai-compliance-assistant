"""Streamlit entrypoint and navigation router for the Policy & Compliance Review Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ui_helpers import init_session_state, inject_corporate_css, render_sidebar

st.set_page_config(
    page_title="GenAI Policy & Compliance Review Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
inject_corporate_css()

pages = [
    st.Page("pages/1_Overview.py", title="1. Overview Dashboard", default=True),
    st.Page("pages/2_Document_Upload.py", title="2. Document Upload & Overview"),
    st.Page("pages/3_Document_Summary.py", title="3. AI Document Summary"),
    st.Page("pages/4_Ask_Your_Document.py", title="4. Ask Your Document"),
    st.Page("pages/5_Compliance_Assessment.py", title="5. Compliance Assessment"),
    st.Page("pages/6_AI_Evaluation.py", title="6. AI Evaluation & Controls"),
    st.Page("pages/7_Reports.py", title="7. Reports & Exports"),
]

navigation = st.navigation(pages)

with st.sidebar:
    st.markdown("## Policy Review Assistant")
    st.caption("GenAI Risk & Compliance Analytics")

render_sidebar()
navigation.run()
