# Architecture and development plan

## Request and data flow

The Next.js interface calls versioned FastAPI routes. Paper discovery fans out through provider adapters; OpenAlex JSON and arXiv Atom records normalize into a shared `Paper` model. The provider-neutral service deduplicates records and reports partial failures. This adapter boundary supports adding Crossref without changing the UI.

The existing paper library remains an atomic JSON repository. Uploaded PDFs have content-hash filenames. PyMuPDF extracts document metadata and text one page at a time. Each extracted page retains its physical one-based PDF page number and, when present, its PDF page label. A heuristic section detector and overlapping chunker produce passages without crossing page or detected section boundaries. Each passage keeps its paper ID, page, optional section heading, and chunk index.

```text
Next.js UI → FastAPI
                ├─ provider search → OpenAlex / arXiv
                ├─ paper library → existing JSON repository
                ├─ uploaded PDF → PyMuPDF → page-aware chunks
                └─ passage repository → JSON or PostgreSQL + pgvector
                                           ├─ keyword retrieval
                                           └─ optional real embeddings
```

## Backend modules

```text
backend/app/
  api/papers.py        versioned discovery, library, processing, passage, and PDF routes
  providers/base.py    provider protocol and error types
  providers/openalex.py
  providers/arxiv.py
  providers/search.py  provider fan-out, deduplication, partial errors
  models.py            paper, passage, and response schemas
  library.py           existing JSON paper-library implementation
  documents.py         PyMuPDF extraction, scan detection, heading/chunk logic
  processing.py        processing states, metadata, passage persistence
  embeddings.py        real OpenAI embeddings adapter
  passages.py          JSON and optional PostgreSQL passage repositories
  retrieval.py         keyword/semantic retrieval and rank fusion
  qa.py                evidence retrieval, answer provider, quote checks, claim verification orchestration
  evaluation.py        replaceable claim-to-passage evaluator protocol and OpenAI baseline
  research_analysis.py source-verified paper field extraction and transparent strength rubric
backend/migrations/    numbered PostgreSQL schema migrations
frontend/src/app/      discovery, library, processing state, passage search
```

## Processing states and page traceability

An uploaded record moves through `not_started`, `processing`, `processed`, `needs_ocr`, or `error`. The upload route processes new PDFs immediately; a process route can retry them. Errors are persisted on the paper record and shown in the interface. PyMuPDF's physical PDF page index is stored as a one-based page number for reliable `#page=N` links. A separate page label is retained if the PDF defines one.

Pages with fewer than 40 non-whitespace extracted characters and embedded image content are flagged as likely scans. This is a heuristic. OCR is not implemented: the status explains that and searchable text from other pages is still indexed. Heading detection is also heuristic, so some sections can be missed or misidentified.

## Persistence and migration stage

The JSON paper library remains the source of paper metadata to avoid breaking Milestone 2. Passage persistence uses a repository boundary. By default it atomically writes `backend/data/passages.json`. If `DATABASE_URL` is configured, the PostgreSQL implementation applies versioned SQL migrations and stores passage text, page metadata, generated English full-text search documents, and 1536-dimensional vectors. Migration `001_create_paper_passages.sql` enables pgvector and creates GIN and HNSW indexes. PostgreSQL currently stores passages only; this is a staged integration, not a full library migration. The runtime database requires PostgreSQL with the pgvector extension available and was not exercised without a server in the development environment.

Local JSON files are for a single developer workspace. They are unsuitable for concurrent multi-user writes. Uploaded papers and runtime indexes are Git-ignored.

## Retrieval

Local keyword search uses BM25-style scoring. PostgreSQL keyword search uses `websearch_to_tsquery` and `ts_rank_cd`. Semantic search is enabled only when `OPENAI_API_KEY` is configured and stored passage vectors are available. `OPENAI_EMBEDDING_MODEL` selects the model, defaulting to `text-embedding-3-small`. The application sends actual passage and query text to the OpenAI embeddings endpoint; no fake production embeddings are generated. Reciprocal-rank fusion combines keyword and semantic rankings. If embeddings are unavailable or the embedding request fails, keyword results remain usable and the API returns a warning.

Search hits join back to saved paper metadata and include title, original PDF URL, passage text, page number, and optional section heading. The API does not return stored embedding arrays.

## Evidence-grounded answers

`POST /api/v1/papers/answer` runs the existing `HybridSearchService` over the current paper library. The request can choose 1–40 passages (default 12, configurable through `QA_RETRIEVAL_LIMIT`). The answer service deduplicates exact repeated text, caps repeated passages per paper, and retains passage IDs and page numbers. If no PDF passage is found, a small lexical match over saved abstracts can provide clearly labeled abstract-only evidence. Abstract evidence has no page number and links to its source record; the system does not imply the full paper was read. The `/api/v1/papers/evidence-analysis` route wraps this answer with source comparison and strength assessment.

`AnswerProvider` separates answer generation from retrieval. The default OpenAI Responses API adapter uses `OPENAI_API_KEY` and `OPENAI_CHAT_MODEL`. It asks for JSON output, with every claim represented alongside a `finding`, `interpretation`, or `speculation` label, citation IDs, and one exact supporting quote per cited ID. The backend checks each ID and quote against the evidence sent in the request. It drops unknown IDs, unknown paper IDs, cross-paper attributions, claims with any fabricated IDs or unsupported quote, and disagreements that do not cite at least two distinct papers. Only evidence used by surviving claims is returned, with exact source text and bibliographic fields. No answer is generated when retrieval finds no evidence. Missing credentials and model errors become API errors; there is no uncited fallback.

### Claim-to-evidence review

`ClaimEvidenceEvaluator` receives one claim/source-passage pair with claim type, exact text, paper metadata, page, section, and source type. The default `OpenAIClaimEvidenceEvaluator` is a prompted Responses API baseline using `OPENAI_VERIFICATION_MODEL` (falls back to `OPENAI_CHAT_MODEL`). It returns Supported, Partially supported, Unsupported, or Contradicted plus a short rationale. Returned indices are rebound to input records; missing/duplicate records invalidate the batch. The resulting source passage ID is set by the backend, never trusted from model output. A claim with multiple citations is Supported only if all passage labels are Supported; all Contradicted yields Contradicted; all Unsupported yields Unsupported; mixed labels yield Partially supported. This preserves quote/ID checks while testing semantic support separately. If the evaluator is missing or fails, the UI says verification is unavailable and assigns no labels.

No confidence score is currently shown. LLM labels and explanations are not calibrated and may be incorrect. Exact quote matching establishes traceability, not entailment; semantic review is a second fallible model judgment, not proof.

### Comparison and strength evaluation

Paper comparison extracts research objective, method, model, dataset, sample/population, metrics, key result, and limitations from the answer's cited passages only. Every non-empty field must provide a citation ID belonging to that paper and an exact quote contained in that passage. Invalid or absent information is rendered as `Not reported`. Each accepted field stores citation ID, passage ID, original page, and quote. Provider failure makes comparison unavailable, rather than displaying fabricated fields.

Agreement and disagreement statements remain answer claims and are independently checked against each cited passage. Cross-paper comparability notes compare only reported model, dataset, metric, sample, and method values. They describe differences or missing information and do not infer why results differ.

The evidence-strength rubric is deterministic and exposes its factor coverage and reasons: direct support labels, full text versus abstract-only sources, reported method/design detail, dataset and sample, evaluation metrics, limitations, contradictions, and whether at least two studies share reported setup dimensions. Strong requires at least three full-text studies, supported-only claims, complete reported comparison fields, and comparable setup. Moderate requires at least two full-text studies, supported claims without contradiction, and reported method/metric overlap. Other mixed or incomplete full-text evidence is Limited; no full text is Insufficient. This threshold rubric cannot grade study quality itself and is not a formal systematic-review framework or proof of truth. It explicitly treats study count as a minimum coverage condition, not a score. When semantic verification or comparison extraction fails, strength is unavailable.

### Future labeled evaluators

No custom model has been trained. A replacement can implement `ClaimEvidenceEvaluator`. For SciFact and future project annotations, store separate train/validation/test JSONL files outside version control. Each row needs a claim, exact evidence passage, project label, rationale, source/paper ID, and split provenance. Keep papers and near-duplicate claims grouped within one split to avoid leakage. Train only on training data, choose settings on validation, and evaluate once on held-out test. Report macro-F1, per-label precision/recall/F1, confusion matrix, and evidence/rationale quality. If confidence is later exposed, measure calibration on a separate held-out calibration partition first. Never commit credentials or private PDFs alongside labels.

## Tests

Backend tests use fixture PDFs with known metadata/text/page numbers and an image-only scanned fixture. They test extraction, page retention, scan status, chunk boundaries and overlap, duplicate and invalid uploads, library cleanup, keyword and semantic retrieval, embedding parsing, multi-paper answers, abstract-only labels, missing evidence/credentials, provider failures, citation mapping, rejection of fabricated IDs, all four claim-support labels, comparison quote/passage mapping, missing metadata, comparability, and strength thresholds. HTTPX `MockTransport` supplies OpenAlex, arXiv, embedding, answer, verification, and comparison responses; tests need no live API or database server.

## Phases

1. **Complete:** Next.js/FastAPI foundation and health route.
2. **Complete:** OpenAlex/arXiv discovery, normalized source-linked records, deduplication, JSON library, PDF upload.
3. **Complete:** PDF extraction, scan detection, page-aware chunking, keyword and optional semantic retrieval, optional PostgreSQL passage store.
4. **Complete:** evidence-grounded question answering, passage citations, separate paper findings and overall evidence, and explicit insufficiency/abstract-only states.
5. **Complete:** claim-to-passage verification, transparent evidence strength, traceable paper comparisons, and visible agreement/disagreement analysis.
6. Background processing, deployment, and advanced research workflows.

## Limitations and safety boundaries

- A discovered record's full-text link does not mean its file has been fetched or parsed. This milestone processes manually uploaded PDFs only.
- OCR and automatic PDF downloads are not implemented.
- Local paper metadata remains JSON-backed even if the optional PostgreSQL passage store is enabled.
- Scan and section detection are heuristics. Users can inspect original PDFs from page-linked results.
- External provider and embedding failures are surfaced; missing source metadata stays missing rather than being fabricated.
