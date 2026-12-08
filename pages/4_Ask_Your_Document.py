"""Page 4: Conversational Document Q&A Assistant with Retrieved Evidence."""

from __future__ import annotations

import streamlit as st

from src.document_retriever import DocumentRetriever, format_no_evidence_message
from src.gemini_service import GeminiService, GeminiServiceError
from src.prompt_templates import QA_SYSTEM_INSTRUCTION, build_qa_prompt
from src.response_validator import NOT_FOUND_STANDARD_TEXT, validate_qa_response
from src.schemas import AnswerStatus, GroundedAnswerLLM, ProcessedDocument, ValidatedAnswer
from src.ui_helpers import (
    check_ai_execution_prerequisites,
    get_status_badge_html,
    init_session_state,
    render_api_setup_instructions,
)

init_session_state()

st.title("Ask Your Document")
st.caption(
    "RAG-powered policy Q&A. Relevant excerpts are retrieved locally via TF-IDF + cosine similarity "
    "before calling Gemini, and every page reference is programmatically verified."
)

SAMPLE_QUESTIONS = [
    "What is the purpose of this policy?",
    "What are the password management requirements?",
    "Does the policy mention multi-factor authentication?",
    "What are the access control procedures?",
    "How are employees' access rights reviewed?",
    "What is the data retention requirement?",
    "Does the policy explain the employee offboarding process?",
    "What are the incident reporting procedures?",
    "Who is responsible for reviewing access permissions?",
]

config = st.session_state["app_config"]
doc: ProcessedDocument | None = st.session_state.get("processed_doc")
retriever: DocumentRetriever | None = st.session_state.get("retriever")
rag = st.session_state["rag_settings"]

if not config.is_api_key_configured:
    render_api_setup_instructions(config)

ready, reason = check_ai_execution_prerequisites()
if not ready and reason:
    st.info(reason)

top_left, top_right = st.columns([4, 1])
with top_left:
    selected_sample = st.selectbox(
        "Sample Compliance Questions",
        options=["-- Select a sample question --"] + SAMPLE_QUESTIONS,
    )
with top_right:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Clear Conversation", use_container_width=True):
        st.session_state["qa_history"] = []
        st.rerun()

ask_sample_clicked = False
if selected_sample != "-- Select a sample question --":
    ask_sample_clicked = st.button(f"Ask: \"{selected_sample}\"", disabled=not ready)


def _execute_qa_turn(question_text: str) -> None:
    assert doc is not None and retriever is not None
    retrieved = retriever.retrieve(
        query=question_text,
        top_k=int(rag["top_k"]),
        min_similarity=float(rag["min_similarity"]),
        config=config,
    )

    if not retrieved:
        no_ev = validate_qa_response(
            raw_json_or_model=GroundedAnswerLLM(
                answer=NOT_FOUND_STANDARD_TEXT,
                evidence_summary=format_no_evidence_message(question_text),
                cited_chunk_ids=[],
                cited_pages=[],
                supporting_excerpts=[],
                answer_status=AnswerStatus.NOT_FOUND,
                facts_vs_interpretation="No matching document excerpts cleared the similarity threshold.",
                limitations="No API call was made because TF-IDF retrieval returned zero relevant chunks.",
            ),
            question=question_text,
            document_id=doc.document_id,
            source_filename=doc.filename,
            retrieved_chunks=[],
            model_used="local-retrieval-shortcircuit",
        )
        st.session_state["qa_history"].append(no_ev)
        return

    service = GeminiService(config=config)
    prompt = build_qa_prompt(question=question_text, retrieved_chunks=retrieved)
    raw_answer = service.generate_structured(
        prompt=prompt,
        system_instruction=QA_SYSTEM_INSTRUCTION,
        response_schema=GroundedAnswerLLM,
    )
    validated = validate_qa_response(
        raw_json_or_model=raw_answer,
        question=question_text,
        document_id=doc.document_id,
        source_filename=doc.filename,
        retrieved_chunks=retrieved,
        model_used=service.model_name,
    )
    st.session_state["qa_history"].append(validated)


user_prompt = st.chat_input("Ask a question about the uploaded policy document...", disabled=not ready)

active_query = None
if ask_sample_clicked and selected_sample != "-- Select a sample question --":
    active_query = selected_sample
elif user_prompt and user_prompt.strip():
    active_query = user_prompt.strip()

if active_query and ready:
    with st.spinner("Retrieving relevant excerpts and generating grounded answer..."):
        try:
            _execute_qa_turn(active_query)
        except GeminiServiceError as exc:
            st.error(exc.message)
        except Exception as exc:
            st.error(f"Unexpected error during Q&A: {exc}")

history: list[ValidatedAnswer] = st.session_state.get("qa_history", [])
if not history:
    st.caption("Ask a question above to view grounded responses, verified page citations, and retrieved evidence.")
else:
    for idx, item in enumerate(reversed(history), start=1):
        with st.container(border=True):
            st.markdown(f"**Question:** {item.question}")
            st.markdown(get_status_badge_html(item.answer_status.value), unsafe_allow_html=True)
            st.write(item.answer)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Evidence Summary**")
                st.caption(item.evidence_summary)
                st.markdown("**Facts vs. Interpretation**")
                st.caption(item.facts_vs_interpretation)
            with c2:
                st.markdown("**Source Page References**")
                if item.validated_references:
                    for ref in item.validated_references:
                        st.caption(
                            f"- {ref.source_filename} — **Page {ref.page_number}** (`{ref.chunk_id}`)"
                        )
                else:
                    st.caption("No verified source citations for this response.")
                st.markdown("**Limitations & Review Guidance**")
                st.caption(item.limitations)

            if item.supporting_excerpts:
                st.markdown("**Supporting Excerpts**")
                for quote in item.supporting_excerpts:
                    st.markdown(f"> {quote}")

            if item.validation_warnings:
                for warn in item.validation_warnings:
                    st.warning(warn)

            with st.expander(f"Retrieved Evidence ({len(item.retrieved_chunks)} chunk(s))"):
                if not item.retrieved_chunks:
                    st.info("No retrieved chunks cleared the similarity threshold.")
                for rc in item.retrieved_chunks:
                    st.markdown(
                        f"**Rank {rc.rank}** · `{rc.chunk.source_filename}` · **Page {rc.chunk.page_number}** · "
                        f"`{rc.chunk.chunk_id}` · Cosine Similarity: `{rc.similarity_score:.4f}`"
                    )
                    st.text(rc.chunk.text)
                    st.divider()
