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
  intelligence.py      collection-scoped gaps, live recommendations, relationships, and review draft export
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

## Advanced research intelligence

`POST /api/v1/papers/research-intelligence` orchestrates existing hybrid QA and evidence analysis, then adds collection intelligence. Gap cards point to IDs from cited answer passages, paper fields remain source-checked by the comparison extractor, and every relationship edge carries citations. Gaps are tagged `current_collection`; they are not claims of field-wide novelty.

Gap rules use traceable signals: partially supported or unsupported claims become follow-up questions; uncommon extracted methods/datasets become limited-coverage suggestions; a missing method–dataset pairing is suggested only if both values were observed separately in the compared subset; and recurring limitations are grouped when normalized extracted text matches. Missing comparison fields create a collection-coverage card and warn that the information may exist elsewhere in a paper. These are exploratory prompts, not proof of novelty.

Recommendations use existing OpenAlex/arXiv adapters. An explainable token-overlap score ranks each question against title/abstract text; optional year bounds, full-text metadata, method substring, and paper-reports-code-link filters narrow results. The score is not research quality. A GitHub/GitLab link is returned only when the paper's indexed text cites a repository URL. The destination's current availability and contents are not independently checked, and missing links are unknown.

Relationship edges derive from source-checked objective/method/dataset fields, reported setup differences, or cross-paper agreement/disagreement claims that pass citation checks and semantic verification. A topic match alone never creates agreement. Conflict cards show the cited papers' reported methods, models, datasets, samples, metrics, and limitations; these contextual differences are not asserted as causes of conflicting results.

The Markdown literature review is assembled from surviving cited claims and only papers referenced by those claims. It includes a research question, individual findings, cross-paper synthesis, agreement/disagreement, limitations, collection gaps, and source-linked references. It is labeled as an editable draft requiring researcher verification, not a systematic review.

## Tests

Backend tests use known PDF fixtures and cover extraction, retrieval, citation checks, comparison, and evidence-strength thresholds. Intelligence tests cover collection-scoped gaps, sparse/repeated coverage, missing pairings, recommendation filters/relevance/code provenance, relationship gates, contradiction mapping, missing metadata, and reference-safe Markdown export. External provider and model responses are mocked; tests require no live API or database.

## Phases

1. **Complete:** Next.js/FastAPI foundation and health route.
2. **Complete:** OpenAlex/arXiv discovery, normalized source-linked records, deduplication, JSON library, PDF upload.
3. **Complete:** PDF extraction, scan detection, page-aware chunking, keyword and optional semantic retrieval, optional PostgreSQL passage store.
4. **Complete:** evidence-grounded question answering, passage citations, separate paper findings and overall evidence, and explicit insufficiency/abstract-only states.
5. **Complete:** claim-to-passage verification, transparent evidence strength, traceable paper comparisons, and visible agreement/disagreement analysis.
6. **Complete:** collection-bounded research gaps, reasoned recommendations, evidence-backed relationship maps, conflict context, and literature-review draft export.
7. **Complete (baseline experiment):** reproducible SciFact claim-evidence training and held-out evaluation. Transformer fine-tuning and manually collected examples remain future work.
8. Background processing, deployment, and additional research workflows.

## Milestone 7: machine-learning experiment

### Dataset and labels

The pipeline downloads the official AllenAI SciFact release from its S3 release URL and records the archive SHA-256 and source metadata in `backend/ml/data/scifact/manifest.json`. It reads `corpus.jsonl`, `claims_train.jsonl` and `claims_dev.jsonl`; the official test file is not scored because SciFact distributes no gold labels for it. The project uses claim-document pairs. Annotated `SUPPORT` maps to **Supported**, `CONTRADICT` maps to **Contradicted**, and a cited document with no annotated rationale maps to **Insufficient evidence**. The input passage is the full abstract, not only gold rationale sentences, to avoid revealing the answer through rationale selection. Dataset structure and label semantics are described in the [SciFact data guide](https://github.com/allenai/scifact/blob/master/doc/data.md), with benchmark context in the [original paper](https://aclanthology.org/2020.emnlp-main.609/). The official license file distinguishes claims/annotations (CC BY 4.0), the S2ORC abstract corpus (ODC-By 1.0), and code (Apache 2.0); users should consult the [license](https://github.com/allenai/scifact/blob/master/LICENSE.md) before redistribution.

No project-specific manual labels are currently collected (0 of the planned approximately 150). `backend/ml/MANUAL_ANNOTATION_GUIDE.md` documents independent labeling, adjudication, provenance, and a JSONL schema. Examples must be genuinely reviewed by annotators; do not synthesize labels to reach the target.

### Split and reproducibility

The checked-in `backend/ml/config/experiment.json` fixes seed 42, preprocessing, hyperparameters and split proportions. A connected-component grouping over claim IDs and every cited evidence document ID keeps related examples together. GroupShuffleSplit makes approximately 60/20/20 train/validation/test partitions from labeled train+dev examples; leakage checks fail if claim IDs or document IDs cross partitions. Validation is reported separately; hyperparameters were not selected using test metrics. The recorded dataset archive SHA and model artifact SHA identify the inputs and output. Downloaded data and the `.joblib` model are ignored and must be recreated with `python -m app.ml prepare` and `python -m app.ml train`.

### Model, evaluation and observed results

The completed model is a scikit-learn pipeline: TF-IDF word unigrams/bigrams followed by class-weighted multinomial logistic regression. It ran on CPU and took about 1.4 seconds in the recorded environment. SciBERT (`allenai/scibert_scivocab_uncased`) was considered but not run because PyTorch, Transformers and CUDA were unavailable. `python -m app.ml train --compare-llm` can score the existing LLM evaluator on the exact same held-out pairs when credentials are configured; that comparison was not run in the recorded experiment because no API key was available.

Recorded held-out results: the ML classifier has 39.8% accuracy, 0.381 macro-F1, and class F1 scores 0.452 Supported, 0.315 Contradicted, 0.377 Insufficient evidence. A most-frequent `DummyClassifier` has 37.9% accuracy and 0.183 macro-F1, and fails to recognize two classes. The test split contains 102 Supported, 53 Contradicted, and 114 Insufficient evidence pairs (majority/minority ratio 2.15). See `backend/ml/results/latest.json` for precision, recall, confusion matrices, split counts, settings and runtime. These results are a small baseline and are not evidence of production reliability. No confidence is displayed; it is not calibrated.

### Application integration and dashboard

`ClaimEvidenceEvaluator` remains the interface used by citation verification. `CLAIM_EVALUATOR=auto` prefers the trained artifact when installed and uses the existing LLM evaluator as fallback; `llm` selects the existing evaluator and `ml` selects the local model when available. The ML model does not bypass the pre-existing citation-ID and exact-quote validation. If both configured evaluator options fail, the answer remains explicitly unverified or fails visibly. The API exposes the read-only experiment record at `/api/v1/ml-experiment`, and the frontend marks completed training separately from a planned experiment, including class balance, metrics, confusion matrix and whether the local artifact is present.

### Hardware and future labeled examples

The baseline needs Python dependencies in `backend/requirements.txt`, a few MB for the model artifact, and ordinary CPU resources. Transformer fine-tuning needs PyTorch and Transformers plus substantially more memory/time; a GPU is recommended, but no such run is claimed. To add manually reviewed data, follow the annotation guide and schema, preserve source/paper IDs and rationale, adjudicate disagreements, and keep all examples from the same paper in one split. Keep a separate held-out test set untouched during tuning. The current experiment does not merge manual examples and SciFact, and reports no manual annotation statistics beyond zero collected.

## Limitations and safety boundaries

- A discovered record's full-text link does not mean its file has been fetched or parsed. This milestone processes manually uploaded PDFs only.
- OCR and automatic PDF downloads are not implemented.
- Local paper metadata remains JSON-backed even if the optional PostgreSQL passage store is enabled.
- Scan and section detection are heuristics. Users can inspect original PDFs from page-linked results.
- External provider and embedding failures are surfaced; missing source metadata stays missing rather than being fabricated.
