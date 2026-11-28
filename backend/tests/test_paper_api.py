from io import BytesIO
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException
from starlette.datastructures import Headers, UploadFile

from app.api import papers as paper_api
from app.api.papers import add_to_library, list_library, remove_from_library, search_papers, upload_paper
from app.library import PaperLibrary
from app.models import Paper
from app.passages import JSONPassageRepository
from app.providers.arxiv import ArxivProvider
from app.providers.openalex import OpenAlexProvider
from app.providers.search import PaperSearchService
from app.processing import PDFDocumentProcessor

FIXTURE_PDF = Path(__file__).parent / "fixtures" / "known_research.pdf"


def test_search_api_merges_mocked_openalex_and_arxiv_results() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org":
            return httpx.Response(200, json={"results": [{
                "id": "https://openalex.org/W1", "title": "Evidence-based systems",
                "publication_year": 2022, "authorships": [],
                "abstract_inverted_index": {"Methods": [0], "help.": [1]},
                "primary_location": {"landing_page_url": "https://openalex.org/W1"},
            }]})
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, text='''<feed xmlns="http://www.w3.org/2005/Atom">
              <entry><id>https://arxiv.org/abs/2201.00123</id><title>Evidence-based systems</title>
              <summary>Methods help.</summary><published>2022-01-01T00:00:00Z</published>
              <link title="pdf" type="application/pdf" href="https://arxiv.org/pdf/2201.00123.pdf" />
              </entry></feed>''')
        raise AssertionError(f"Unexpected provider URL: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        service = PaperSearchService([OpenAlexProvider(client), ArxivProvider(client)])
        response = search_papers("evidence systems", 20, service)
    assert len(response.papers) == 1
    assert set(response.papers[0].providers) == {"openalex", "arxiv"}
    assert response.provider_errors == {}


def test_search_route_empty_and_all_provider_failure_behaviors() -> None:
    class EmptyProvider:
        name = "openalex"

        def search(self, query: str, limit: int):
            return []

    assert search_papers("no match", 20, PaperSearchService([EmptyProvider()])).papers == []
    with pytest.raises(HTTPException) as blank_query:
        search_papers("   ", 20, PaperSearchService([EmptyProvider()]))
    assert blank_query.value.status_code == 422

    class FailingProvider:
        name = "arxiv"

        def search(self, query: str, limit: int):
            raise RuntimeError("service timeout")

    with pytest.raises(HTTPException) as failure:
        search_papers("topic", 20, PaperSearchService([FailingProvider()]))
    assert failure.value.status_code == 502


def test_library_add_remove_and_pdf_upload(tmp_path: Path, monkeypatch) -> None:
    repo = PaperLibrary(tmp_path / "library.json")
    passage_repo = JSONPassageRepository(tmp_path / "passages.json")
    monkeypatch.setattr(paper_api, "UPLOAD_DIR", tmp_path / "uploads")
    processor = PDFDocumentProcessor(repo, passage_repo, tmp_path / "uploads")
    item = Paper(
        paper_id="arxiv:2401.00001", title="A paper", authors=["A. Author"], abstract="A summary",
        publication_year=2024, source_url="https://arxiv.org/abs/2401.00001",
        pdf_url="https://arxiv.org/pdf/2401.00001.pdf", provider="arxiv", providers=["arxiv"],
        full_text_available=True,
    )
    assert add_to_library(item, repo).paper_id == item.paper_id
    assert add_to_library(item, repo).paper_id == item.paper_id
    assert len(list_library(repo).papers) == 1

    with pytest.raises(HTTPException) as invalid:
        upload_paper(UploadFile(filename="notes.txt", file=BytesIO(b"not pdf")), repo, processor)
    assert invalid.value.status_code == 415

    pdf_bytes = FIXTURE_PDF.read_bytes()
    upload = UploadFile(filename="review.pdf", file=BytesIO(pdf_bytes), headers=Headers({"content-type": "application/pdf"}))
    record = upload_paper(upload, repo, processor)
    assert record.full_text_available is True
    assert record.provider == "upload"
    assert record.processing_status == "processed"
    assert record.page_count == 2
    assert record.title == "Known Page Test Paper"
    assert len(passage_repo.get_for_paper(record.paper_id)) > 0
    assert (tmp_path / "uploads" / Path(record.pdf_url).name).is_file()
    duplicate = upload_paper(
        UploadFile(filename="review.pdf", file=BytesIO(pdf_bytes), headers=Headers({"content-type": "application/pdf"})),
        repo,
        processor,
    )
    assert duplicate.paper_id == record.paper_id
    assert len(list_library(repo).papers) == 2
    assert remove_from_library(item.paper_id, repo, passage_repo).status_code == 204
    assert len(list_library(repo).papers) == 1
    uploaded_pdf = tmp_path / "uploads" / Path(record.pdf_url).name
    assert remove_from_library(record.paper_id, repo, passage_repo).status_code == 204
    assert not uploaded_pdf.exists()
    assert passage_repo.get_for_paper(record.paper_id) == []
    assert list_library(repo).papers == []


def test_upload_with_pdf_signature_but_invalid_structure_reports_processing_error(tmp_path: Path, monkeypatch) -> None:
    repo = PaperLibrary(tmp_path / "library.json")
    passage_repo = JSONPassageRepository(tmp_path / "passages.json")
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(paper_api, "UPLOAD_DIR", upload_dir)
    processor = PDFDocumentProcessor(repo, passage_repo, upload_dir)
    upload = UploadFile(filename="broken.pdf", file=BytesIO(b"%PDF-1.4\nnot really a PDF"), headers=Headers({"content-type": "application/pdf"}))

    record = upload_paper(upload, repo, processor)
    assert record.processing_status == "error"
    assert record.processing_error
    assert "could not be opened" in record.processing_error.lower()
