# Research Paper Summarizer with Source Links

An evidence-first research assistant for discovering academic papers, collecting PDFs, and searching cited passages. The first research focus is approaches for reducing hallucinations in large language models.

## Project status

Milestone 1 created the Next.js frontend and FastAPI service. Milestone 2 added live OpenAlex and arXiv discovery, a persistent paper library, and manual PDF uploads. Milestone 3 added page-aware PDF text extraction and hybrid passage search. Milestone 4 added evidence-grounded question answering. Milestone 5 adds claim-support checks, transparent evidence-strength reasoning, and a source-linked paper comparison table. Milestone 6 adds collection-bounded gap analysis, paper recommendations, evidence-backed relationships, conflict context, and an editable literature review draft.

Milestone 7 adds an actual SciFact machine-learning experiment: a trained TF-IDF + logistic-regression claim/evidence classifier, a grouped held-out evaluation, and a dashboard. It is a modest baseline, not a transformer or a claim of research-grade reliability.

## Architecture

```text
Next.js browser UI → FastAPI routes
                         ├─ OpenAlex and arXiv provider adapters
                         ├─ JSON paper library (existing storage)
                         ├─ local uploaded PDFs → PyMuPDF → page-aware chunks
                         └─ passage repository: JSON or optional PostgreSQL/pgvector
```

Providers normalize their records into one paper model, so sources such as Crossref can be added later. PDF processing stores physical page numbers and detected section headings with each text chunk. Local JSON remains the default and keeps the existing library working. PostgreSQL/pgvector is an optional passage-store stage; paper metadata remains in JSON for now.

## Project structure

```text
frontend/src/app/          Research discovery, library, and passage search UI
backend/app/api/papers.py  Versioned search, library, processing, and PDF routes
backend/app/providers/     OpenAlex, arXiv, and provider-neutral search
backend/app/documents.py   PyMuPDF extraction and section-aware chunking
backend/app/processing.py  PDF processing lifecycle and metadata updates
backend/app/passages.py    JSON and optional PostgreSQL passage stores
backend/app/retrieval.py   Keyword, semantic, and hybrid retrieval
backend/app/qa.py          Evidence-restricted answer provider and citation checks
backend/app/evaluation.py  Modular claim-to-passage support evaluator
backend/app/research_analysis.py  Comparison extraction and evidence-strength rules
backend/app/intelligence.py  Collection gap analysis, recommendations, relationships, and Markdown export
backend/migrations/        Versioned PostgreSQL schema migrations
backend/tests/             Mocked integrations and known-text PDF fixtures
backend/data/              Local library and passages (runtime, Git-ignored)
backend/uploads/           Private uploaded PDFs (runtime, Git-ignored)
docs/architecture.md       Detailed data flow, choices, and limitations
```

## Setup and run

Requirements: Python 3.11+, Node.js, and npm. Copy `.env.example` to `.env` if you need to configure optional services. Keep secrets and private PDFs out of Git.

In one terminal:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000 --env-file ..\.env
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:3000. The API documentation is at http://localhost:8000/docs. Set `NEXT_PUBLIC_API_BASE_URL` when the backend uses a different address.

## Configuration

- `OPENALEX_API_KEY` is optional for limited testing and recommended for regular discovery. arXiv does not require a key.
- `OPENAI_API_KEY` enables real embeddings for semantic search. The default `OPENAI_EMBEDDING_MODEL` is `text-embedding-3-small`. Without a key, keyword search remains available and the UI reports semantic search as unavailable. Passage text and queries are sent to the configured embeddings service when enabled.
- The same `OPENAI_API_KEY` enables evidence-grounded answer generation through the OpenAI Responses API. `OPENAI_CHAT_MODEL` selects the answer model (default `gpt-6.2-astra`), and `QA_RETRIEVAL_LIMIT` sets the default passage limit (1–40, default 12). Missing credentials or provider errors return a visible error; the app never falls back to an uncited general answer.
- `OPENAI_VERIFICATION_MODEL` optionally selects the model used for claim-support verification and paper-field extraction. It defaults to `OPENAI_CHAT_MODEL`. Verification is a prompted LLM baseline, not a trained or calibrated classifier; no confidence score is shown.
- `CLAIM_EVALUATOR=auto|ml|llm` selects claim evaluation. `auto` loads the local SciFact model when its artifact exists, then falls back to the LLM evaluator. `ml` requests the local classifier, while a missing model uses the configured LLM fallback. The trained artifact is deliberately Git-ignored; after installation, set `SCIFACT_MODEL_PATH` to its path. Exact quote matching and citation-ID checks still run before semantic evaluation.
- `DATABASE_URL` is optional. Set it to a PostgreSQL connection string to enable the pgvector passage store. The app applies numbered SQL migrations on startup and requires permission to install PostgreSQL's `vector` extension. Leave it empty for the local JSON passage store. The paper library remains JSON-backed in this milestone.

## Search and PDF behavior

Uploaded PDFs are checked and processed with PyMuPDF. Extractable text is divided into overlapping chunks that retain the paper ID, physical one-based PDF page number, PDF page label when available, section heading when detected, and chunk index. Search results link to the original uploaded PDF at the cited page.

Keyword retrieval uses BM25-style scoring in local JSON storage or PostgreSQL full-text search. When real vectors exist, semantic retrieval is combined with keyword results using reciprocal-rank fusion. No placeholder embeddings are generated. Pages with little extractable text and embedded image content are flagged as possibly scanned. OCR is not implemented; the interface says so and indexes other text pages if available.

## Milestone 7: claim verification experiment

The reproducible dataset and training instructions are in [docs/architecture.md](docs/architecture.md#milestone-7-machine-learning-experiment). Run `cd backend; python -m app.ml prepare` to fetch the official SciFact archive and write a SHA-256 manifest, then `python -m app.ml train` to train/evaluate and record `backend/ml/results/latest.json`. The corpus and trained model artifact are local and ignored by Git. SciFact train/dev annotations are used; its official test labels are hidden, so the project makes a separate seeded train/validation/held-out-test split from labeled train+dev pairs, grouping connected claims and cited papers to prevent cross-split leakage. The experiment currently has 740 train, 250 validation, and 269 test pairs; no manually labeled project examples have been collected. The optional 150-example target is only a future collection goal, not fake data.

The first completed model is a CPU-friendly TF-IDF word unigram/bigram vectorizer followed by class-weighted multinomial logistic regression. It achieved 39.8% held-out accuracy and 0.381 macro-F1; the most-frequent baseline achieved 37.9% accuracy and 0.183 macro-F1. The evaluation is small and has class imbalance; this does not establish dependable scientific verification. The existing LLM evaluator comparison was not run because no API key was available. Confidence is not shown or calibrated. See the architecture guide for SciFact label mapping, source license notes, manual annotation protocol, resource requirements, and limitations.

Key routes include `GET /api/v1/papers/search?q=...`, `GET/POST /api/v1/papers/library`, `DELETE /api/v1/papers/library/{paper_id}`, `POST /api/v1/papers/upload`, `POST /api/v1/papers/library/{paper_id}/process`, `GET /api/v1/papers/library/{paper_id}/passages`, `GET /api/v1/papers/passages/search?q=...`, `POST /api/v1/papers/answer`, `POST /api/v1/papers/evidence-analysis`, and `GET /api/v1/papers/uploads/{filename}`.

`POST /api/v1/papers/research-intelligence` reuses hybrid retrieval, claim verification, paper comparison, and live OpenAlex/arXiv discovery. It returns evidence-linked candidate gaps, recommendations with year/full-text/method filters, code repository links only when a paper's indexed text reports them, and relationships with explanations and citation IDs. Gaps describe the current collection, not the whole field. The dashboard exports a Markdown literature-review draft from grounded answer claims and actual cited library papers; the draft must be reviewed and edited.

The answer route uses existing hybrid passage search. It checks citation IDs, paper mappings, and exact supporting quotes before showing any claim. The `/api/v1/papers/evidence-analysis` route then evaluates each claim against each cited passage as Supported, Partially supported, Unsupported, or Contradicted. A quote match only proves the quote exists; the separate semantic evaluator can still be wrong, so inspect the linked excerpt and explanation. Individual findings, agreements/disagreements, overall evidence, and comparisons are separate. Comparison fields carry exact source excerpts, passage IDs, and pages; missing values read `Not reported`. Abstract-based answers are labeled and never assigned a PDF page number.

Evidence strength is a transparent rule-based analytical aid based on support labels, full-text availability, reported design details, sample/dataset context, limitations, and comparable setups. Paper count is only a minimum coverage condition and never sufficient by itself. This is not a formal systematic-review grade or proof of truth. If verification or comparison fails, the rating is unavailable rather than guessed.

## Tests and checks

Run backend tests with `cd backend; python -m pip install -r requirements-dev.txt; python -m pytest`. Tests use known fixture PDFs and mocked OpenAlex, arXiv, embedding, and answer-model responses; they do not require live services or PostgreSQL.

## Current limitations

- Discovered papers are not automatically downloaded; users can upload a PDF manually.
- OCR is not implemented. Scan detection is heuristic, and flagged pages cannot be text-searched.
- Section detection is heuristic and may miss unusual headings.
- The paper library and default passage store use local JSON intended for a single workspace, not concurrent multi-user deployment. The optional PostgreSQL passage adapter is staged and needs a configured PostgreSQL server for runtime verification.
- Semantic search requires API credentials and service availability. On embedding failure, keyword search remains available with a warning.
- Claim support and comparison fields use an LLM baseline and may misclassify entailment or omit details. Labels are not calibrated probabilities. The evidence-strength rubric is conservative and coarse, and does not replace expert review.
- Gap analysis is limited to retrieved papers; repeated limitations are grouped only when extracted wording matches exactly. It cannot establish field-wide novelty or prove that a missing method/dataset pairing has never been published.
- Recommendation relevance is an explainable title/abstract term-overlap score, not a scholarly quality score. A GitHub/GitLab link means the paper cites a repository URL; the remote repository's current availability and contents are not independently checked. No link means unknown, not that code does not exist.
- The relationship map uses source-checked comparison fields or verified cross-paper claims. It may miss relationships when metadata is missing and never infers agreement from a shared topic.
- The exported review is a draft, not a complete systematic review, and requires researcher review.

## Future labeled evaluator data

No custom classifier has been trained. A future implementation can replace the `ClaimEvidenceEvaluator` using SciFact and separately labeled project examples. Keep `train.jsonl`, `validation.jsonl`, and `test.jsonl` in private, Git-ignored data storage. Record the claim, exact passage, one of the four project labels, rationale, and source identifiers. Split by paper and grouped near-duplicate claim to prevent leakage. Use training data for fitting, validation for model selection, and hold out test data until final evaluation. Report macro-F1, per-label precision/recall/F1, and a confusion matrix. Show confidence only after evaluation on held-out calibration data. Never include private PDFs or credentials in the dataset or Git.
