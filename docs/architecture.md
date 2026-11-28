# Architecture and development plan

## Current request flow

The browser calls versioned FastAPI routes. The search route passes a query to a provider-neutral service, which invokes each configured adapter. OpenAlex JSON and arXiv Atom entries are converted into the same `Paper` model before results reach the UI. A local JSON repository stores saved records and writes replacements atomically. Uploaded PDFs use content-hash storage names and are removed when the corresponding paper leaves the library.

```text
Next.js UI
   | REST
FastAPI routes
   |             \
Search service    Paper library interface
 |          |          |
OpenAlex   arXiv     JSON repository now
                       PostgreSQL later
```

## Backend modules

```text
backend/app/
  api/papers.py        versioned search, library, upload, and PDF routes
  providers/base.py    provider protocol and error type
  providers/openalex.py
  providers/arxiv.py
  providers/search.py  fan-out, duplicate merging, provider error reporting
  models.py            normalized paper and response schemas
  library.py           repository boundary and JSON implementation
```

The provider protocol lets Crossref or Unpaywall be added without changing response models or frontend components. Search uses synchronous HTTPX clients in FastAPI worker threads; the providers do not share API-specific assumptions. OpenAlex accepts an optional `OPENALEX_API_KEY` environment variable. arXiv uses its public Atom API. HTTP calls have a timeout.

## Search behavior and data boundaries

- DOI is the preferred deduplication key. If DOI is unavailable, normalized title and year are used. Merged records preserve the provider list and prefer the record that identifies a full-text location. Exact PDF uploads are deduplicated by content hash; matching filenames alone are not enough to merge separate uploads.
- A failure from one provider does not hide results from another. The response includes per-provider errors; if every provider fails, the API returns 502. Successful zero-result searches return an empty list.
- Missing metadata remains missing. The UI labels unavailable fields and displays only source-provided values.
- `full_text_available` records provider open-access/PDF metadata. It does not mean the application has downloaded or extracted full text. Uploaded files are labeled as uploaded, with extraction deferred to the next milestone.
- The local JSON repository is a single-workspace development implementation. Its API boundary is intended to be replaced by PostgreSQL for shared/multi-user use.
- Uploads are limited to 25 MB, checked for `.pdf` extension, media type, and `%PDF-` signature, and stored with random names. The visible title for an upload comes from its filename; author, abstract, DOI, and extracted paper text remain empty until a later processing phase.

## Tests

Provider tests use HTTPX `MockTransport` with controlled OpenAlex JSON and arXiv Atom responses. They cover metadata normalization, abstract reconstruction, direct PDF status, duplicates, partial failures, and no-result/total-failure behavior. Library tests use temporary storage for add, duplicate add, reload, removal, and upload validation. No automated test depends on live research services.

## Phases

1. **Complete:** frontend foundation and API health check.
2. **Complete:** OpenAlex/arXiv discovery, source-linked normalized records, deduplication, local library, manual PDF storage.
3. PyMuPDF extraction, section/page-aware passages, and explicit abstract-only/full-text analysis.
4. PostgreSQL persistence, full-text search, embeddings, and hybrid retrieval.
5. Retrieved-evidence-only answer generation, citation validation, verification labels, and abstention.
6. Study comparisons, visible disagreement, and transparent evidence strength.
7. Background processing, deployment, and advanced research workflows.

## Risks and limitations

- Provider coverage, metadata quality, rate limits, and open access vary. OpenAlex now expects an API key for routine use; anonymous access is only suitable for limited testing. Configure a key through an environment variable, never source code.
- Full-text metadata is not proof that a given URL is currently reachable. The UI exposes original links and does not state that papers have been parsed.
- Local JSON storage is not a multi-user database and can lose updates if multiple application processes write simultaneously. PostgreSQL is required before concurrent deployment.
- PDF signatures reject common non-PDF files but do not validate every structural aspect of the PDF. PyMuPDF ingestion will add deeper parsing and error handling in the next milestone.
