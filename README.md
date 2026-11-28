# Research Paper Summarizer with Source Links

An evidence-first research assistant for discovering papers, comparing findings, and answering questions with source citations. The first collection focuses on approaches for reducing hallucinations in large language models.

## Project status

Milestone 1 added the Next.js/TypeScript frontend and FastAPI service. Milestone 2 adds live paper discovery through OpenAlex and arXiv, a locally persisted paper library, and manual PDF uploads. PDF text extraction and AI research answers are later milestones; uploaded files are stored but their contents are not analyzed yet.

## Architecture

```text
Browser (Next.js / React / TypeScript / Tailwind)
        | versioned REST API
FastAPI backend
   |                   |
Provider adapters      JSON library + local PDF storage
  |          |
OpenAlex    arXiv
```

Provider adapters normalize native API records into one paper model. A provider-neutral search service merges duplicate records and reports partial outages. The local JSON library is behind a repository class so PostgreSQL can replace it in a later phase. Uploads have server-generated filenames, a 25 MB limit, and a PDF-signature check. Search, saved records, source links, and uploads are separate from later evidence analysis.

## Project structure

```text
frontend/                 Next.js application
  src/app/                 Research discovery and library interface
backend/                  FastAPI application
  app/api/papers.py        Search, library, upload, and PDF routes
  app/providers/           OpenAlex, arXiv, and provider-neutral search
  app/library.py           JSON-backed library repository
  app/models.py            Normalized paper model
  tests/                   Mocked API and library tests
backend/data/              Local library file (created at runtime, Git-ignored)
backend/uploads/           Local PDF files (created at runtime, Git-ignored)
docs/architecture.md      Architecture, safeguards, and roadmap
```

## Roadmap

1. **Foundation:** dashboard shell, health endpoint, documentation.
2. **Paper discovery (complete):** OpenAlex/arXiv search, normalized records, deduplication, saved library, manual PDF uploads. Crossref can be added as another provider.
3. **PDF processing:** PyMuPDF extraction, sections, page-aware passages, and clear full-text versus abstract analysis status.
4. **Search and storage:** PostgreSQL, full-text search, pgvector, and hybrid retrieval.
5. **Evidence answers:** modular LLM integration, passage-level citations, verification labels, and insufficient-evidence responses.
6. **Comparison and quality:** methods/results/limitations comparisons, visible conflicts, and transparent evidence assessment.
7. **Later capabilities:** background processing, deployment, research gaps, recommendations, exports, and alerts.

## Requirements and configuration

- Frontend: Node.js and npm; Next.js, React, TypeScript, and Tailwind CSS.
- Backend: Python 3.11+ recommended; FastAPI, Uvicorn, HTTPX, and python-multipart.
- OpenAlex: set `OPENALEX_API_KEY` in your environment or local `.env` for ongoing use. OpenAlex currently provides a small anonymous testing budget and a free key for regular access. arXiv's public Atom API does not need a key.
- Do not commit `.env` files, API keys, or downloaded/uploaded papers.

## Run locally

In one terminal:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:3000. The frontend calls `http://localhost:8000`; set `NEXT_PUBLIC_API_BASE_URL` if the backend uses another address. API documentation is at http://localhost:8000/docs. When using the repository-root `.env` file, start Uvicorn with `--env-file ..\.env` from the `backend` directory so the OpenAlex key is loaded.

Run backend tests with `cd backend; python -m pip install -r requirements-dev.txt; python -m pytest`. These tests use mocked provider responses and do not call live APIs.

The REST routes are `GET /api/v1/papers/search?q=...`, `GET/POST /api/v1/papers/library`, `DELETE /api/v1/papers/library/{paper_id}`, `POST /api/v1/papers/upload`, and `GET /api/v1/papers/uploads/{filename}`.

## Accuracy and current limits

- Search records are provider metadata, not independently verified research findings. Original links and the providers that returned a paper are kept with each record.
- DOI is the primary duplicate key; normalized title/year are used when DOI is missing. A duplicate from multiple sources keeps provider provenance and prefers a record with a full-text link. Identical uploaded PDFs are deduplicated by a content hash; filenames alone are not treated as proof that two uploads are the same paper.
- OpenAlex and arXiv can fail independently. Partial results show a warning; failure of all providers returns an error; a successful empty search shows an empty state.
- “Full text available” means the provider identifies an open PDF/location. The app does not fetch or parse provider PDFs yet. Uploaded PDFs are marked “PDF uploaded · extraction next.”
- The local JSON library supports one local workspace and is not suitable for concurrent multi-user deployment. PostgreSQL is planned for a later milestone.
