"""Paper discovery, library management, and manual PDF upload routes."""

import hashlib
import os
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse

from app.library import PaperLibrary
from app.models import LibraryResponse, Paper, SearchResponse
from app.providers.arxiv import ArxivProvider
from app.providers.openalex import OpenAlexProvider
from app.providers.search import PaperSearchService, SearchUnavailable

router = APIRouter(tags=["papers"])
DATA_DIR = Path(os.getenv("RESEARCH_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))
UPLOAD_DIR = Path(os.getenv("RESEARCH_UPLOAD_DIR", Path(__file__).resolve().parents[2] / "uploads"))
library = PaperLibrary(DATA_DIR / "library.json")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def get_search_service():
    with httpx.Client(timeout=httpx.Timeout(20.0)) as client:
        yield PaperSearchService([OpenAlexProvider(client), ArxivProvider(client)])


def get_library() -> PaperLibrary:
    return library


@router.get("/papers/search", response_model=SearchResponse)
def search_papers(
    q: Annotated[str, Query(min_length=1, max_length=300)],
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    service: PaperSearchService = Depends(get_search_service),
) -> SearchResponse:
    query = q.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Enter a research topic, title, or keyword.")
    try:
        return service.search(query, limit)
    except SearchUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/papers/library", response_model=LibraryResponse)
def list_library(repo: PaperLibrary = Depends(get_library)) -> LibraryResponse:
    return LibraryResponse(papers=repo.list())


@router.post("/papers/library", response_model=Paper, status_code=status.HTTP_201_CREATED)
def add_to_library(paper: Paper, repo: PaperLibrary = Depends(get_library)) -> Paper:
    stored, _ = repo.add(paper)
    return stored


@router.delete("/papers/library/{paper_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_from_library(paper_id: str, repo: PaperLibrary = Depends(get_library)) -> Response:
    paper = next((item for item in repo.list() if item.paper_id == paper_id), None)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper was not found in the research library.")
    if not repo.remove(paper_id):
        raise HTTPException(status_code=404, detail="Paper was not found in the research library.")
    if paper.provider == "upload" and paper.pdf_url:
        filename = Path(str(paper.pdf_url)).name
        uploaded_path = UPLOAD_DIR / filename
        if uploaded_path.parent == UPLOAD_DIR and uploaded_path.is_file():
            uploaded_path.unlink()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/papers/upload", response_model=Paper, status_code=status.HTTP_201_CREATED)
def upload_paper(
    file: Annotated[UploadFile, File()],
    repo: PaperLibrary = Depends(get_library),
) -> Paper:
    filename = Path(file.filename or "paper.pdf").name
    if not filename.lower().endswith(".pdf") or file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail="Upload a PDF file.")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF files must be 25 MB or smaller.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="The uploaded file does not contain a valid PDF signature.")
    digest = hashlib.sha256(content).hexdigest()
    paper_id = f"upload:{digest}"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / f"{digest}.pdf"
    if not destination.exists():
        destination.write_bytes(content)
    paper = Paper(
        paper_id=paper_id, title=Path(filename).stem,
        provider="upload", providers=["upload"], full_text_available=True,
        pdf_url=f"/api/v1/papers/uploads/{destination.name}", uploaded_filename=filename,
    )
    stored, created = repo.add(paper)
    if not created and str(stored.pdf_url) != str(paper.pdf_url):
        destination.unlink(missing_ok=True)
    return stored


@router.get("/papers/uploads/{filename}")
def get_uploaded_pdf(filename: str) -> FileResponse:
    if Path(filename).name != filename or not filename.endswith(".pdf"):
        raise HTTPException(status_code=404, detail="PDF was not found.")
    path = UPLOAD_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="PDF was not found.")
    return FileResponse(path, media_type="application/pdf", filename=filename)
