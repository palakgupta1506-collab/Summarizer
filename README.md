# Research Paper Summarizer with Source Links

An evidence-first research assistant for discovering academic papers, collecting PDFs, and searching cited passages. The first research focus is approaches for reducing hallucinations in large language models.

## Project status

Milestone 1 created the Next.js frontend and FastAPI service. Milestone 2 added live OpenAlex and arXiv discovery, a persistent paper library, and manual PDF uploads. Milestone 3 adds page-aware PDF text extraction, searchable passages, keyword and optional semantic retrieval, and processing status in the interface.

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
- `DATABASE_URL` is optional. Set it to a PostgreSQL connection string to enable the pgvector passage store. The app applies numbered SQL migrations on startup and requires permission to install PostgreSQL's `vector` extension. Leave it empty for the local JSON passage store. The paper library remains JSON-backed in this milestone.

## Search and PDF behavior

Uploaded PDFs are checked and processed with PyMuPDF. Extractable text is divided into overlapping chunks that retain the paper ID, physical one-based PDF page number, PDF page label when available, section heading when detected, and chunk index. Search results link to the original uploaded PDF at the cited page.

Keyword retrieval uses BM25-style scoring in local JSON storage or PostgreSQL full-text search. When real vectors exist, semantic retrieval is combined with keyword results using reciprocal-rank fusion. No placeholder embeddings are generated. Pages with little extractable text and embedded image content are flagged as possibly scanned. OCR is not implemented; the interface says so and indexes other text pages if available.

Key routes include `GET /api/v1/papers/search?q=...`, `GET/POST /api/v1/papers/library`, `DELETE /api/v1/papers/library/{paper_id}`, `POST /api/v1/papers/upload`, `POST /api/v1/papers/library/{paper_id}/process`, `GET /api/v1/papers/library/{paper_id}/passages`, `GET /api/v1/papers/passages/search?q=...`, and `GET /api/v1/papers/uploads/{filename}`.

## Tests and checks

Run backend tests with `cd backend; python -m pip install -r requirements-dev.txt; python -m pytest`. Tests use known fixture PDFs and mocked OpenAlex, arXiv, and embedding API responses; they do not require live services or PostgreSQL.

## Current limitations

- Discovered papers are not automatically downloaded; users can upload a PDF manually.
- OCR is not implemented. Scan detection is heuristic, and flagged pages cannot be text-searched.
- Section detection is heuristic and may miss unusual headings.
- The paper library and default passage store use local JSON intended for a single workspace, not concurrent multi-user deployment. The optional PostgreSQL passage adapter is staged and needs a configured PostgreSQL server for runtime verification.
- Semantic search requires API credentials and service availability. On embedding failure, keyword search remains available with a warning.
