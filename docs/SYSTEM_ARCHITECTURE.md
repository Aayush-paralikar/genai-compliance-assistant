# System Architecture

## 1. Overview
The **GenAI-Powered Policy and Compliance Review Assistant** is a modular Python + Streamlit application designed for risk and compliance analysts reviewing enterprise policy PDFs. It pairs deterministic local text processing and Retrieval-Augmented Generation (RAG) with Google's official `google-genai` Python SDK.

## 2. High-Level Architecture Diagram

```
+-------------------------------------------------------------------+
|                     Streamlit Multipages UI                       |
|  app.py + pages/1_Overview .. 7_Reports + src/ui_helpers.py       |
+-------------------------------------------------------------------+
        |                   |                      |
        v                   v                      v
+---------------+   +----------------+   +--------------------------+
| PDF Processor |   | Text Chunker   |   | TF-IDF RAG Retriever     |
| PyMuPDF       |-->| Overlapping    |-->| Scikit-learn TfidfVec +  |
| (In-Memory)   |   | Page-Aware     |   | Cosine Similarity        |
+---------------+   +----------------+   +--------------------------+
                                                   |
                           Explicit User Consent   | Top-k Excerpts Only
                                                   v
+-------------------------------------------------------------------+
|               Prompt Engineering & Gemini Service                 |
|  src/prompt_templates.py  +  src/gemini_service.py                |
|  Official `google-genai` SDK -> client.interactions.create        |
|  (store=False, JSON Schema response_format, system_instruction)   |
+-------------------------------------------------------------------+
                                                   |
                                                   v
+-------------------------------------------------------------------+
|         Post-Generation Controls & Business Workflows             |
|  response_validator.py  <-->  citation_manager.py                 |
|    - JSON & Pydantic validation                                   |
|    - Anti-hallucination chunk_id & page_number verification       |
|    - Secret redaction & prompt-injection checks                   |
+-------------------------------------------------------------------+
        |                   |                      |
        v                   v                      v
+---------------+   +----------------+   +--------------------------+
| Summarizer    |   | Compliance     |   | Evaluation & Reports     |
| Executive     |   | 14+ Control    |   | Offline/Live QA Checks   |
| Summary       |   | Checklist      |   | MD / JSON / CSV / PDF    |
+---------------+   +----------------+   +--------------------------+
```

## 3. Core Architectural Decisions

### 3.1 Official Google GenAI Python SDK & Interactions API
- Uses `google-genai` (`from google import genai`), avoiding the deprecated `google-generativeai` library.
- Targets the Interactions API (`client.interactions.create(...)`), Google's currently recommended unified interface for Gemini models, with `store=False` so policy excerpts are not persisted server-side for multi-turn state caching.
- Uses `response_format={"type": "text", "mime_type": "application/json", "schema": ...}` with Pydantic JSON schemas to enforce structured JSON responses.
- Omits deprecated sampling parameters (`temperature`, `top_p`, `top_k`) removed/deprecated in modern Gemini models, relying instead on explicit `system_instruction` rules and JSON schema constraints for deterministic behavior.
- Supports configurable `GEMINI_MODEL` via environment variables (`.env`) so model upgrades do not require code changes.

### 3.2 In-Memory Local Processing & Lightweight RAG
- Uploaded PDFs remain in memory (`bytes` inside Streamlit `st.session_state`) and are never written to disk by default.
- Text extraction uses PyMuPDF (`fitz`) page by page, preserving original 1-based page numbers.
- Retrieval uses `scikit-learn`'s `TfidfVectorizer` (unigrams + bigrams, sublinear TF) and `cosine_similarity`, avoiding heavy local embedding models, GPUs, or external vector databases so the app runs smoothly on Windows 11 with 8 GB RAM.

### 3.3 Defense-in-Depth Validation Layer
- Model outputs are never rendered raw. Every answer, summary, and checklist finding passes through `response_validator.py` and `citation_manager.py`.
- Any chunk ID or page number claimed by the LLM that does not match an actual retrieved `RetrievedChunk` is rejected, and ungrounded positive claims are downgraded to `UNCLEAR`.

## 4. Module Inventory
- `src/config.py`: `.env` loading via `python-dotenv`, parameter bounds, safe secret handling.
- `src/schemas.py`: Pydantic v2 data models for documents, chunks, Q&A, summaries, and compliance findings.
- `src/pdf_processor.py`: Extension, magic-byte (`%PDF-`), size, encryption, page-limit, and empty/scanned-page checks.
- `src/text_chunker.py`: Page-scoped overlapping text splitting with natural boundary snapping.
- `src/document_retriever.py`: TF-IDF index construction, top-k cosine similarity search, and representative chunk selection.
- `src/prompt_templates.py`: System instructions, `<untrusted_policy_excerpts>` delimiters, and prompt-injection defenses.
- `src/gemini_service.py`: Official `google-genai` SDK wrapper, retry logic for transient errors, and user-friendly exception mapping.
- `src/citation_manager.py`: Verifies `chunk_id`, true `page_number`, and verbatim excerpt presence.
- `src/response_validator.py`: JSON parsing, Pydantic validation, citation verification, and credential redaction.
- `src/document_summarizer.py`: Representative chunk selection and executive policy summary generation.
- `src/compliance_checker.py`: 14-category default internal-control checklist, custom criteria support, and cost-saving empty-retrieval short-circuiting.
- `src/evaluation.py`: Automated evaluation suite (offline mocked and live Gemini) testing groundedness, refusal, schema validity, and prompt injection resistance.
- `src/report_generator.py`: 14-section compliance review report builder with Markdown, JSON, CSV, and PDF exports.
- `src/ui_helpers.py`: Corporate UI CSS theme, sidebar controls, consent gate, and session isolation helpers.
