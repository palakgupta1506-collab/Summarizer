# Architecture and development plan

## Request flow

The browser will call FastAPI REST endpoints. FastAPI will coordinate provider adapters and processing services, while persistence and retrieval stay behind repository/search interfaces. A question-answer request will retrieve page-aware passages first; a model may only synthesize from those passages. The response schema will carry claim text, passage identifiers, paper metadata, source URLs, and verification status so the UI can render citations and paper-level findings separately from collection-level synthesis.

## Proposed backend modules

```text
backend/app/
  api/v1/              HTTP routes and request/response schemas
  providers/           OpenAlex, arXiv, Crossref, optional Unpaywall
  ingestion/           PDF validation, PyMuPDF extraction, sectioning
  retrieval/           PostgreSQL full-text and pgvector hybrid ranking
  evidence/            answer orchestration, citation validation, abstention
  repositories/        persistence interfaces and PostgreSQL implementation
```

The initial health route is under `/api/v1`. Later routes should preserve that version prefix. Provider-specific records should be normalized at the adapter boundary. Extracted passages should retain page index, extracted section, and source document identity; page values are recorded only when extraction actually provides them.

## Phases

1. Foundation and service health.
2. Multi-provider paper discovery and normalized collection records.
3. Upload, PDF extraction, page-aware passages, and abstract/full-text labels.
4. PostgreSQL persistence and hybrid lexical/semantic retrieval.
5. Retrieved-evidence-only answers, citations, verification labels, and abstention.
6. Study comparison, disagreement visibility, and transparent evidence assessment.
7. Background processing, deployment, and optional advanced research workflows.

## Accuracy boundaries

- A search result is not evidence for a claim until the cited source passage is retrieved and shown.
- Abstract-based analysis and full-text analysis must be labeled distinctly.
- A generated answer must not create a citation from model text. Citation metadata comes from stored source records.
- Verification labels describe support in the retrieved text; they do not establish scientific truth.
- Conflicting findings and method differences should remain visible. Correlation, experimental findings, and causal language must not be conflated.
- When retrieval yields no adequate passages, return a specific insufficient-evidence answer.

## Risks and limitations

- Provider coverage, metadata quality, IDs, API quotas, and open-access availability vary.
- PDF columns, tables, footnotes, and scanned documents can produce extraction errors; extraction quality needs inspection and later evaluation.
- Hybrid retrieval improves recall but cannot guarantee completeness. Missed studies can bias a synthesis.
- Evidence classification is context-sensitive and requires labeled evaluation; a model score should not be presented as proof.
- Database and model services are intentionally absent from the first milestone, so the starter UI reports readiness without suggesting papers have been processed.
