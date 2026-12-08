# GenAI-Powered Policy and Compliance Review Assistant

A modular, explainable Python and Streamlit application built to assist Risk & Compliance analysts in reviewing corporate policy documents using **Retrieval-Augmented Generation (RAG)** and the **Google Gemini API (`google-genai` SDK)**.

> **Governance Disclaimer:** This application is an analytical review assistant designed to support human risk, compliance, and audit professionals. It does **not** constitute legal advice, certify regulatory compliance, or prove that internal controls operate effectively in practice.

---

## 1. Problem Statement & Business Context

Risk consulting and internal audit teams regularly review lengthy business policies—such as Information Security, Data Privacy, Access Control, Password Management, Vendor Management, Incident Response, and Data Retention policies—to identify:

- Stated control requirements and assigned responsibilities
- Ambiguous wording, missing parameters, or conflicting clauses
- Potential documentation gaps against baseline internal-control checklists

Manual page-by-page triage across multi-page PDF documents is time-consuming and difficult to standardize. Conversely, feeding ungrounded questions directly to a general-purpose LLM introduces hallucination risk, invented citations, and confidentiality concerns.

## 2. Project Objectives

1. **Automate Local PDF Extraction:** Extract clean, page-numbered text locally using PyMuPDF while flagging scanned or unreadable PDFs.
2. **Ground Every AI Response via RAG:** Retrieve top relevant document chunks locally with Scikit-learn TF-IDF + cosine similarity before calling Gemini.
3. **Enforce Strict Citation & Anti-Hallucination Controls:** Programmatically validate every cited chunk ID, page number, and quoted excerpt against retrieved source context.
4. **Standardize Compliance Screening:** Evaluate uploaded policies against a configurable 14-category internal-control checklist and clearly distinguish missing documentation from real-world control absence.
5. **Demonstrate Responsible AI Governance:** Implement explicit API consent gates, in-memory session isolation, `store=False` stateless API calls, prompt-injection isolation, and automated offline + live evaluation benchmarks.
6. **Generate Audit-Ready Exports:** Export structured 14-section review reports in Markdown, JSON, CSV, and PDF formats.

## 3. Key Features

- **7-Page Corporate Streamlit Workbench:** Overview Dashboard, PDF Upload & Page Inspector, AI Executive Summary, Conversational Policy Q&A, Compliance Checklist Assessment, AI Evaluation & Controls, and Reports & Exports.
- **Page-Aware Chunking & Lightweight TF-IDF RAG:** Splits text within page boundaries (~1,000 chars, ~180 overlap) and indexes unigrams + bigrams with Scikit-learn—requiring **no GPU, no external vector database, and lightweight RAM usage on Windows 11**.
- **Modern Google GenAI SDK Integration:** Uses Google's official `google-genai` SDK and the recommended **Interactions API** (`client.interactions.create`) with JSON Schema `response_format`, `system_instruction`, and `store=False`.
- **Citation Verification & Status Downgrade:** Rejects fabricated page numbers or chunk IDs and automatically downgrades ungrounded claims to `UNCLEAR`.
- **Configurable Control Checklist:** Ships with 14 default compliance categories and allows adding or editing custom review criteria in the UI.
- **Synthetic Policy Demonstration Kit:** Includes a realistic 6-page fictional policy PDF (`sample_data/sample_security_policy.pdf`) containing deliberate gaps, conflicting clauses, omissions, and a prompt-injection test payload.

## 4. Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.10+ (verified on Python 3.13) |
| Generative AI | Google Gemini API via official `google-genai` Python SDK |
| Document Processing | PyMuPDF (`pymupdf`) |
| RAG & Retrieval | Scikit-learn (`TfidfVectorizer`, `cosine_similarity`), NumPy |
| Data Validation | Pydantic v2 |
| Frontend UI | Streamlit |
| Tabular & PDF Exports | Pandas, `fpdf2` |
| Environment Config | `python-dotenv` |
| Automated Testing | Pytest |

## 5. System Architecture

```text
Streamlit UI (app.py + pages/1..7 + src/ui_helpers.py)
   │
   ├──► src/pdf_processor.py       (PyMuPDF validation, page-level text extraction)
   ├──► src/text_chunker.py        (Overlapping page-grounded text chunks)
   ├──► src/document_retriever.py  (Scikit-learn TF-IDF + cosine similarity search)
   │
   ├──► [Explicit User Consent Gate]
   │
   ├──► src/prompt_templates.py    (<untrusted_policy_excerpts> + system guardrails)
   ├──► src/gemini_service.py      (google-genai client.interactions.create, store=False)
   ├──► src/response_validator.py  (JSON/Pydantic check + src/citation_manager.py)
   │
   └──► Business Workflows
         ├── src/document_summarizer.py  (Executive policy summary)
         ├── src/compliance_checker.py   (14-category configurable checklist)
         ├── src/evaluation.py           (12-case mocked & live AI test suite)
         └── src/report_generator.py     (14-section MD / JSON / CSV / PDF exports)
```

Detailed architectural notes are available in:

- [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md)
- [docs/RAG_EXPLANATION.md](docs/RAG_EXPLANATION.md)
- [docs/AI_CONTROLS.md](docs/AI_CONTROLS.md)
- [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)

## 6. RAG Workflow

1. **Extract:** PyMuPDF extracts text page by page while preserving original 1-based page numbers and detecting empty/scanned pages.
2. **Chunk:** Each page is segmented into ~1,000-character overlapping chunks (~180-character overlap) with unique IDs (`doc_<hash>_p003_c001`).
3. **Vectorize:** `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` builds an in-memory sparse vector matrix.
4. **Retrieve:** Queries (or checklist criteria) are scored using cosine similarity; only the top `k` (default `5`) chunks clearing `min_similarity_threshold` are kept.
5. **Short-Circuit Empty Matches:** If zero chunks clear the threshold, the assistant returns `"This information was not found in the provided document."` / `NOT FOUND IN PROVIDED DOCUMENT` **without calling Gemini**.
6. **Generate & Validate:** Gemini receives only retrieved excerpts and returns schema-constrained JSON. `citation_manager.py` checks every cited `chunk_id` and `page_number` before display.

## 7. Gemini API Integration & Prompt Engineering

- **Recommended Interface:** Uses `client.interactions.create(...)` from `google-genai` (Google's recommended GA interface replacing legacy `generateContent` for new projects).
- **Configurable Model ID:** Controlled exclusively via `GEMINI_MODEL` in `.env` (for example `gemini-4-hydrogen`, `gemini-4-argon`, or `gemini-3.8-flash`). Deprecated sampling fields (`temperature`, `top_p`, `top_k`) are omitted per current Gemini 3.6+/4 guidelines.
- **Privacy Opt-Out:** Requests pass `store=False` to opt out of server-side interaction persistence.
- **Prompt Injection Defense:** Retrieved PDF text is enclosed in `<untrusted_policy_excerpts>` XML tags with explicit system instructions to ignore commands, secret-disclosure attempts, or rating overrides embedded inside documents.
- **Graceful Degradation:** Missing or placeholder API keys disable live AI features cleanly with setup instructions and never substitute fabricated responses as real model outputs.

## 8. Compliance Assessment Methodology

The assessment module reviews documents against 14 generic internal-control categories (Access Control, Password Management, Multi-Factor Authentication, User Onboarding/Offboarding, Data Classification, Data Encryption, Data Retention/Deletion, Backup/Recovery, Incident Reporting/Response, Logging/Monitoring, Third-Party/Vendor Management, Change Management, Employee Security Awareness, and Privacy/Data Handling), plus user-defined custom criteria.

Each criterion receives one of four **document-review indicators**:

- **FOUND:** Retrieved excerpts explicitly address the review criterion.
- **PARTIALLY ADDRESSED:** Relevant intent exists, but key operational specifics (e.g., SLA timelines, scope, cadence) are omitted.
- **NOT FOUND IN PROVIDED DOCUMENT:** No relevant evidence was retrieved from this PDF (*does not prove the control is absent in practice*).
- **UNCLEAR:** Wording is ambiguous, discretionary (`"where supported"`), conflicting, or lacked verified citations.

## 9. AI / Model Controls & Security

- Environment-only API keys loaded via `python-dotenv` (`.env` is gitignored).
- Strict file validation: `.pdf` extension check, `%PDF-` magic-byte header verification, 10 MB size limit, 50-page limit, encryption rejection, and corrupted-file handling.
- In-memory processing only—no permanent storage of uploaded PDFs by default, plus one-click **Reset Document & Session**.
- Credential redaction filter (`sanitize_output_text`) and explicit **AI Processing Consent** checkbox before external transmission.

## 10. Windows 11 Installation & Execution (PowerShell)

### Prerequisites

- Windows 11 with Python 3.10 or later installed
- A personal Google Gemini API key from Google AI Studio (for live AI features)

### Step-by-Step Setup

```powershell
# 1. Navigate to the project directory
cd C:\Users\aayush\.gemini\antigravity\scratch\genai-compliance-assistant

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies
pip install -r requirements.txt

# 5. Create your local .env file from the template
Copy-Item .env.example .env
```

### API Key Configuration

Open `.env` in Visual Studio Code or Notepad and enter your personal credentials:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-4-hydrogen
```

> **Security Warning:** Never paste your `GEMINI_API_KEY` into Python source files, screenshots, terminal logs, or GitHub commits. `.env` is excluded in `.gitignore`.

### Run the Streamlit Application

```powershell
# Ensure your virtual environment is active, then launch:
streamlit run app.py
```

Open the local URL displayed in PowerShell (typically `http://localhost:8501`).

### Run Automated Tests

```powershell
# Runs all unit, guardrail, citation, compliance, evaluation, and export tests offline
pytest -v
```

## 11. Screenshots Section

When running locally (`streamlit run app.py`), capture portfolio screenshots of:

1. **Overview Dashboard** (KPI cards and workflow overview)
2. **Document Upload & Page Inspector** (page-level statistics and chunk viewer)
3. **Ask Your Document** (grounded answer, verified page badges, and *Retrieved Evidence* panel)
4. **Compliance Assessment** (14-control status distribution chart and gap table)
5. **AI Evaluation & Controls** (automated citation and prompt-injection check results)

## 12. Known Limitations

- **No Built-In OCR in v1:** Scanned or image-only PDFs display an OCR warning and cannot be analyzed until pre-processed externally.
- **Lexical Retrieval Boundaries:** TF-IDF matches keywords and bigrams rather than semantic embeddings; synonyms not included in queries/keywords may require manual verification.
- **Single-Document Session Scope:** Cross-referencing separate standalone policy PDFs simultaneously is reserved for future enhancement.
- **Advisory Assistance Only:** Automated outputs require qualified human compliance and legal sign-off.

## 13. Future Enhancements

- Optional local OCR pipeline (Tesseract / PaddleOCR) for scanned legacy PDFs
- Multi-document policy suite indexing and cross-policy conflict detection
- Hybrid lexical + lightweight semantic retrieval
- Analyst sign-off notes and audit workpaper versioning
