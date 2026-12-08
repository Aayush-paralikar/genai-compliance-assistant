# Retrieval-Augmented Generation (RAG) Explanation

## 1. Why Use RAG for Policy Review?
Sending an entire 50-page policy PDF directly into a prompt on every question increases latency, cost, and the risk of context dilution ("lost in the middle"). Worse, asking an LLM without grounded document excerpts risks plausible-sounding policy hallucinations.

**Retrieval-Augmented Generation (RAG)** solves this by splitting the document into indexed segments, retrieving only the most relevant excerpts for a given query, and instructing the Gemini model to answer **exclusively** from those retrieved excerpts with verifiable page references.

## 2. Step-by-Step Pipeline in This Application

### Step 1: Page-Aware PDF Extraction (`src/pdf_processor.py`)
- PyMuPDF reads the uploaded PDF page by page (`1..N`).
- Each page's text is normalized (fixing line endings and redundant spaces while keeping paragraph structure).
- Empty or image-only pages trigger scanned-PDF warnings (OCR is intentionally excluded in v1).

### Step 2: Overlapping Text Chunking (`src/text_chunker.py`)
- Each page is split independently into chunks of approximately **1,000 characters** (configurable 800–1,200) with **180 characters of overlap** (configurable 150–200).
- Splitting **within** page boundaries guarantees that every `TextChunk` belongs to one exact `page_number` and carries a unique `chunk_id` (`doc_<hash>_p003_c001`).
- Overlap prevents rules split across chunk boundaries (e.g., a condition at the bottom of chunk 1 and its exception at the top of chunk 2) from losing context.

### Step 3: TF-IDF Vectorization (`src/document_retriever.py`)
- All chunks are converted into sparse numerical vectors using Scikit-learn's `TfidfVectorizer`:
  - **Lowercasing & English stop-word removal** (with automatic fallback if a tiny document only contains stop-words).
  - **N-gram range `(1, 2)`**: captures both single keywords (`encryption`, `retention`) and two-word compliance phrases (`multi-factor`, `access review`, `incident response`).
  - **Sublinear Term Frequency (`sublinear_tf=True`)**: dampens repeated boilerplate words (e.g., repeating the company name in headers) so distinctive control terms carry higher weight.

### Step 4: Cosine Similarity Retrieval
- When an analyst asks a question or runs a compliance checklist item, the query is projected into the same TF-IDF vector space.
- `cosine_similarity` scores every chunk from `0.0` to `1.0`.
- Only the top `k` chunks (default `5`, configurable `4–6`) that meet `min_similarity_threshold` (default `0.05`) are passed forward.
- If **zero chunks** meet the threshold, the system returns a transparent "not found" result immediately **without calling the Gemini API**, saving quota and eliminating hallucination risk on irrelevant queries.

### Step 5: Grounded Generation & Citation Validation (`src/citation_manager.py`, `src/response_validator.py`)
- Retrieved chunks are formatted inside `<untrusted_policy_excerpts>` XML delimiters along with their `chunk_id` and `page` metadata.
- Gemini returns structured JSON containing `cited_chunk_ids`, `cited_pages`, and `supporting_excerpts`.
- Before rendering in the UI, `validate_citations()` checks every claimed `chunk_id` and `page_number` against the actual `RetrievedChunk` list. Any fabricated citation is stripped and flagged; true page numbers always come from the Python chunk index, never from unverified LLM text.

## 3. Known Limitations of Lexical TF-IDF RAG
- **Synonym Mismatch:** If a policy uses `"two-step verification"` instead of `"multi-factor authentication"`, pure lexical TF-IDF may score lower unless related keywords appear (which is why our compliance checklist includes rich keyword lists per criterion).
- **Cross-Page Clauses:** Long multi-page lists where a heading sits on page 2 and sub-bullets continue on page 3 may require reviewing adjacent pages manually.
- **No OCR:** Scanned image-only PDFs produce zero text chunks until pre-processed with an OCR tool.
