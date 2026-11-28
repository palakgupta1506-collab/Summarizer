"""Paper discovery, library management, and manual PDF upload routes."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.documents import PDFProcessingError
from app.library import PaperLibrary
from app.ml.dashboard import MLExperimentDashboard, get_ml_experiment_dashboard
from app.ml.runtime import create_configured_claim_evaluator
from app.intelligence import (
    ResearchIntelligenceResponse,
    analyze_research_gaps,
    build_literature_review,
    build_relationships,
    find_repository_link,
    recommend_papers,
)
from app.embeddings import OpenAIEmbeddingProvider
from app.models import LibraryResponse, Paper, PassageListResponse, PassageSearchResponse, PassageView, SearchResponse
from app.passages import JSONPassageRepository, PassageRepository, PostgresPassageRepository
from app.providers.arxiv import ArxivProvider
from app.providers.openalex import OpenAlexProvider
from app.providers.search import PaperSearchService, SearchUnavailable
from app.processing import PDFDocumentProcessor
from app.qa import AnswerProviderError, AnswerResponse, EvidenceAnswerService, OpenAIAnswerProvider
from app.research_analysis import (
    EvidenceAnalysisResponse,
    OpenAIPaperComparisonExtractor,
    ResearchEvidenceAnalysisService,
)
from app.retrieval import HybridSearchService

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


@lru_cache(maxsize=4)
def _passage_repository(database_url: str) -> PassageRepository:
    if database_url:
        migrations_dir = Path(__file__).resolve().parents[2] / "migrations"
        return PostgresPassageRepository(database_url, migrations_dir)
    return JSONPassageRepository(DATA_DIR / "passages.json")


def get_passage_repository() -> PassageRepository:
    try:
        return _passage_repository(os.getenv("DATABASE_URL", "").strip())
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Passage storage is unavailable: {exc}") from exc


def get_document_processor(
    repo: PaperLibrary = Depends(get_library),
    passage_repo: PassageRepository = Depends(get_passage_repository),
):
    with httpx.Client(timeout=httpx.Timeout(90.0)) as client:
        embedder = OpenAIEmbeddingProvider(client) if os.getenv("OPENAI_API_KEY") else None
        yield PDFDocumentProcessor(repo, passage_repo, UPLOAD_DIR, embedder)


def get_hybrid_search_service(
    passage_repo: PassageRepository = Depends(get_passage_repository),
):
    with httpx.Client(timeout=httpx.Timeout(45.0)) as client:
        embedder = OpenAIEmbeddingProvider(client) if os.getenv("OPENAI_API_KEY") else None
        yield HybridSearchService(passage_repo, embedder)


def get_answer_service(
    passage_repo: PassageRepository = Depends(get_passage_repository),
):
    with httpx.Client(timeout=httpx.Timeout(60.0)) as client:
        embedder = OpenAIEmbeddingProvider(client) if os.getenv("OPENAI_API_KEY") else None
        answer_provider = OpenAIAnswerProvider(client) if os.getenv("OPENAI_API_KEY") else None
        search = HybridSearchService(passage_repo, embedder)
        try:
            configured_limit = int(os.getenv("QA_RETRIEVAL_LIMIT", "12"))
        except ValueError:
            configured_limit = 12
        evaluator = create_configured_claim_evaluator(client)
        yield EvidenceAnswerService(
            search, answer_provider, evidence_evaluator=evaluator,
            retrieval_limit=min(max(configured_limit, 1), 40),
        )


def get_research_analysis_service():
    with httpx.Client(timeout=httpx.Timeout(60.0)) as client:
        extractor = OpenAIPaperComparisonExtractor(client)
        yield ResearchEvidenceAnalysisService(extractor)


@router.get("/ml-experiment", response_model=MLExperimentDashboard)
def ml_experiment_dashboard() -> MLExperimentDashboard:
    return get_ml_experiment_dashboard()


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
def remove_from_library(
    paper_id: str,
    repo: PaperLibrary = Depends(get_library),
    passage_repo: PassageRepository = Depends(get_passage_repository),
) -> Response:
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
    try:
        passage_repo.replace_for_paper(paper_id, [])
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Paper was removed but passage cleanup failed: {exc}") from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/papers/upload", response_model=Paper, status_code=status.HTTP_201_CREATED)
def upload_paper(
    file: Annotated[UploadFile, File()],
    repo: PaperLibrary = Depends(get_library),
    processor: PDFDocumentProcessor = Depends(get_document_processor),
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
    if stored.processing_status == "not_started":
        stored = processor.process(stored.paper_id)
    return stored


@router.post("/papers/library/{paper_id}/process", response_model=Paper)
def process_library_paper(
    paper_id: str,
    processor: PDFDocumentProcessor = Depends(get_document_processor),
) -> Paper:
    try:
        return processor.process(paper_id)
    except PDFProcessingError as exc:
        raise HTTPException(status_code=404 if "not found" in str(exc).lower() else 422, detail=str(exc)) from exc


@router.get("/papers/library/{paper_id}/passages", response_model=PassageListResponse)
def list_paper_passages(
    paper_id: str,
    repo: PaperLibrary = Depends(get_library),
    passage_repo: PassageRepository = Depends(get_passage_repository),
) -> PassageListResponse:
    if repo.get(paper_id) is None:
        raise HTTPException(status_code=404, detail="Paper was not found in the research library.")
    passages = [PassageView(**item.model_dump(exclude={"embedding"})) for item in passage_repo.get_for_paper(paper_id)]
    return PassageListResponse(paper_id=paper_id, passages=passages)


@router.get("/papers/passages/search", response_model=PassageSearchResponse)
def search_passages(
    q: Annotated[str, Query(min_length=1, max_length=1000)],
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    repo: PaperLibrary = Depends(get_library),
    service: HybridSearchService = Depends(get_hybrid_search_service),
) -> PassageSearchResponse:
    query = q.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Enter a search phrase.")
    return service.search(query, repo.list(), limit)


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    retrieval_limit: int = Field(default=12, ge=1, le=40)


class ResearchIntelligenceRequest(AnswerRequest):
    year_from: int | None = Field(default=None, ge=1900, le=2100)
    year_to: int | None = Field(default=None, ge=1900, le=2100)
    full_text_only: bool = False
    code_only: bool = False
    method: str | None = Field(default=None, max_length=100)


@router.post("/papers/answer", response_model=AnswerResponse)
def answer_question(
    request: AnswerRequest,
    repo: PaperLibrary = Depends(get_library),
    service: EvidenceAnswerService = Depends(get_answer_service),
) -> AnswerResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Enter a research question.")
    try:
        return service.answer(question, repo.list(), request.retrieval_limit)
    except AnswerProviderError as exc:
        code = 503 if "not configured" in str(exc).lower() else 502
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.post("/papers/evidence-analysis", response_model=EvidenceAnalysisResponse)
def analyze_research_evidence(
    request: AnswerRequest,
    repo: PaperLibrary = Depends(get_library),
    answer_service: EvidenceAnswerService = Depends(get_answer_service),
    analysis_service: ResearchEvidenceAnalysisService = Depends(get_research_analysis_service),
) -> EvidenceAnalysisResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Enter a research question.")
    try:
        answer = answer_service.answer(question, repo.list(), request.retrieval_limit)
        return analysis_service.analyze(answer, repo.list())
    except AnswerProviderError as exc:
        code = 503 if "not configured" in str(exc).lower() else 502
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.post("/papers/research-intelligence", response_model=ResearchIntelligenceResponse)
def research_intelligence(
    request: ResearchIntelligenceRequest,
    repo: PaperLibrary = Depends(get_library),
    passage_repo: PassageRepository = Depends(get_passage_repository),
    answer_service: EvidenceAnswerService = Depends(get_answer_service),
    analysis_service: ResearchEvidenceAnalysisService = Depends(get_research_analysis_service),
    search_service: PaperSearchService = Depends(get_search_service),
) -> ResearchIntelligenceResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Enter a research question.")
    papers = repo.list()
    try:
        answer = answer_service.answer(question, papers, request.retrieval_limit)
        analysis = analysis_service.analyze(answer, papers)
    except AnswerProviderError as exc:
        code = 503 if "not configured" in str(exc).lower() else 502
        raise HTTPException(status_code=code, detail=str(exc)) from exc

    warnings: list[str] = []
    try:
        discovered = search_service.search(question, limit=30)
    except SearchUnavailable as exc:
        discovered = SearchResponse(query=question, papers=[], providers_searched=[], provider_errors={})
        warnings.append(f"Paper recommendations are unavailable because discovery sources failed: {exc}")
    code_urls: dict[str, tuple[str, str]] = {}
    for paper in [*papers, *discovered.papers]:
        if not paper.uploaded_filename:
            continue
        try:
            for passage in passage_repo.get_for_paper(paper.paper_id):
                code_url = find_repository_link(passage.text)
                if code_url:
                    code_urls[paper.paper_id] = (code_url, passage.passage_id)
                    break
        except Exception:
            continue
    gaps = analyze_research_gaps(answer, analysis)
    recommendations = recommend_papers(
        discovered, question, year_from=request.year_from, year_to=request.year_to,
        full_text_only=request.full_text_only, method=request.method, code_only=request.code_only, code_urls=code_urls,
    )
    return ResearchIntelligenceResponse(
        question=question, answer=answer, analysis=analysis,
        gaps=gaps,
        relationships=build_relationships(answer, analysis), recommendations=recommendations,
        literature_review_markdown=build_literature_review(question, answer, gaps),
        recommendation_warnings=warnings + [f"{name}: {message}" for name, message in discovered.provider_errors.items()],
    )


@router.get("/papers/uploads/{filename}")
def get_uploaded_pdf(filename: str) -> FileResponse:
    if Path(filename).name != filename or not filename.endswith(".pdf"):
        raise HTTPException(status_code=404, detail="PDF was not found.")
    path = UPLOAD_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="PDF was not found.")
    return FileResponse(path, media_type="application/pdf", headers={"Content-Disposition": f'inline; filename="{filename}"'})
