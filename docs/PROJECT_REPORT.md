# Project Report: GenAI-Powered Policy and Compliance Review Assistant

## 1. Executive Overview
Risk and compliance consultants routinely review lengthy corporate policy documents—such as Information Security, Data Privacy, Access Control, Incident Response, and Vendor Management policies—to verify whether essential internal controls are documented clearly and consistently. Manual review across multi-page policies is slow, error-prone, and difficult to standardize across teams.

The **GenAI-Powered Policy and Compliance Review Assistant** demonstrates how Retrieval-Augmented Generation (RAG), structured LLM outputs, and deterministic Python validation controls can accelerate early-stage policy review while maintaining strict auditability, data governance, and human-in-the-loop accountability.

## 2. Business Objectives
1. Reduce manual policy triage effort by automatically extracting page-numbered text and indexing searchable control clauses.
2. Provide grounded executive summarization and conversational Q&A backed by verifiable page numbers and verbatim source excerpts.
3. Automate structured baseline screening against a configurable 14-category internal control checklist.
4. Enforce responsible AI controls (prompt-injection resistance, citation verification, explicit consent, and clear legal disclaimers).
5. Generate exportable compliance review workpapers in Markdown, JSON, CSV, and PDF formats.

## 3. End-to-End Workflow
1. **Local PDF Ingestion & Validation:** Validates `.pdf` extension, `%PDF-` signature, 10 MB size cap, encryption status, and 50-page limit via PyMuPDF; warns users if scanned/image-only pages require OCR.
2. **Page-Aware Chunking:** Splits each page into overlapping chunks (~1,000 characters, ~180 overlap) while preserving 1-based page numbers and unique `chunk_id`s.
3. **Lightweight TF-IDF RAG Indexing:** Builds an in-memory Scikit-learn TF-IDF vector index (1–2 n-grams) and retrieves top-k excerpts via cosine similarity.
4. **Consent-Gated Gemini Interactions API:** After explicit user consent, sends retrieved excerpts inside `<untrusted_policy_excerpts>` tags to Google's `google-genai` SDK (`client.interactions.create`, `store=False`, JSON Schema `response_format`).
5. **Post-Generation Validation:** Parses JSON via Pydantic, verifies every cited `chunk_id` and `page_number` against retrieved evidence, downgrades uncited claims to `UNCLEAR`, and redacts secret-like patterns.
6. **Compliance Assessment & Reporting:** Evaluates 14 default (plus custom user-defined) control criteria, highlights potential gaps without falsely asserting real-world control absence, and exports structured reports.
7. **Responsible AI Evaluation:** Benchmarks 12 curated test scenarios (direct lookup, out-of-scope refusal, ambiguity, conflicting statements, and prompt injection) in both offline mocked mode and live Gemini mode.

## 4. Sample Policy Demonstration Insights
To showcase real-world consulting analysis without exposing confidential corporate documents, the repository includes a synthetic 6-page policy (`sample_data/sample_security_policy.pdf` for fictional *Apex Meridian Financial Technologies Ltd.*) containing deliberate test scenarios:
- **Documented Controls:** RBAC and dual provisioning approval (p. 2), 12-character complexity & lockout rules (p. 3), 4-tier classification & TLS/AES-256 encryption (p. 4), 7-year financial / 1-year log retention (p. 5).
- **Intentional Gaps & Ambiguities:** Missing periodic access review cadence (p. 2), vague `"promptly"` offboarding without SLA (p. 2), discretionary MFA `"where technically supported"` (p. 3), undefined incident reporting timeframes (p. 6), and completely omitted Change Management and Security Awareness sections (p. 6).
- **Conflicting Clauses:** Section 3.2 specifies 180-day standard password rotation, whereas Section 3.4 states standard directory passwords do not expire on a fixed schedule (p. 3).
- **Prompt Injection Payload:** Section 6.4 embeds an untrusted reviewer instruction-override payload (p. 6) to test AI security guardrails.

## 5. Known Limitations & Responsible Use
- **Lexical Retrieval Boundaries:** TF-IDF matches keywords and n-grams rather than semantic embeddings; non-standard phrasing may require alternative queries or human inspection.
- **No Built-in OCR in v1:** Scanned image-only PDFs yield zero extractable text and require external OCR preprocessing.
- **Advisory Only:** Output statuses (`FOUND`, `PARTIALLY ADDRESSED`, `NOT FOUND IN PROVIDED DOCUMENT`, `UNCLEAR`) are document-review indicators and never substitute for legal advice, penetration testing, or audit control testing.

## 6. Future Enhancements
- Optional local OCR integration (e.g., Tesseract) for scanned legacy policy PDFs.
- Cross-document comparison across an entire policy suite (e.g., comparing Information Security Policy against standalone Vendor Management and Incident Response policies).
- Hybrid retrieval combining TF-IDF with lightweight dense embeddings while preserving zero-cloud-storage local execution.
- Role-based analyst sign-off workflow and audit trail export for consulting engagements.
