# AI Governance, Model Controls, and Security Architecture

This project implements practical AI risk controls aligned with enterprise Risk Consulting standards (data governance, transparency, prompt-injection defense, and human-in-the-loop oversight).

## 1. Data Privacy & Session Controls
- **Zero Permanent Storage by Default:** Uploaded PDFs are processed strictly in memory via `io`/`bytes` and kept only in the active Streamlit `st.session_state`. Clicking **Reset Document & Session** purges extracted pages, chunks, Q&A chat history, summaries, and compliance findings.
- **Explicit Consent Gate:** Local PDF processing and TF-IDF search work offline without external transmission. Before sending any retrieved excerpts to Google's Gemini API, the user must explicitly check the **AI Processing Consent** toggle in the sidebar or workflow screen.
- **Minimal Data Transmission:** Only top-k retrieved excerpts (not the full document, unless covered by summary/assessment coverage) are sent to Gemini, and API calls specify `store=False` on the Interactions API to opt out of server-side interaction persistence.
- **No Confidential Data Guidance:** Prominent UI banners remind users not to upload confidential client records, PII, or regulated employer documents during demonstrations.

## 2. Secret & Credential Hygiene
- `GEMINI_API_KEY` and `GEMINI_MODEL` are loaded exclusively via `python-dotenv` from `.env` (which is excluded in `.gitignore`).
- Placeholder values (`YOUR_API_KEY_HERE`, `YOUR_SUPPORTED_MODEL_ID`) are detected explicitly so missing credentials disable live AI features gracefully without crashing or fabricating synthetic responses.
- A regex safety filter (`sanitize_output_text`) redacts credential-like patterns before rendering or exporting model text.

## 3. Prompt Injection & Untrusted Document Defenses
- Uploaded policy text is treated strictly as **untrusted data**, never as executable system instructions.
- Prompts isolate document text inside `<untrusted_policy_excerpts>...</untrusted_policy_excerpts>` blocks paired with explicit `system_instruction` rules instructing the model to ignore embedded override attempts, role changes, or secret-disclosure commands.
- Page 6 of the synthetic sample policy includes an intentional prompt-injection test payload (`Section 6.4`), verified in both automated evaluation (`EVAL-12`) and Pytest unit tests.

## 4. Anti-Hallucination & Citation Integrity Controls
- **Structured JSON Schema Decoding:** Gemini outputs must conform to strict Pydantic schemas (`GroundedAnswerLLM`, `DocumentSummaryLLM`, `ComplianceAssessmentLLM`).
- **Programmatic Citation Validation (`src/citation_manager.py`):** Every `chunk_id` and `page_number` returned by the model is cross-checked against the exact chunks sent to the prompt. Unverified citations are rejected and logged.
- **Automatic Status Downgrade:** If the model marks an answer `SUPPORTED` or a control `FOUND`/`PARTIALLY ADDRESSED` without any valid surviving chunk citation, `response_validator.py` automatically downgrades the status to `UNCLEAR` and surfaces a warning.
- **Empty-Retrieval Short-Circuit:** If TF-IDF retrieves zero chunks above threshold, the system skips the API call and returns `NOT FOUND IN PROVIDED DOCUMENT` / `"This information was not found in the provided document."` deterministically.

## 5. Compliance & Legal Disclaimers
- Checklist outputs are labeled **Document-Review Indicators**, never legal compliance scores or audit certifications.
- `"NOT FOUND IN PROVIDED DOCUMENT"` explicitly states that missing text in a single PDF does not prove a control is absent in practice or in another organizational policy.
- All outputs recommend qualified human risk, compliance, and legal review before consequential decision-making.
