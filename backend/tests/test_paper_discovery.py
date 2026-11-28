"""Provider integration tests mock HTTP responses instead of using live services."""

import httpx

from app.models import Paper
from app.providers.arxiv import ARXIV_URL, ArxivProvider
from app.providers.openalex import OPENALEX_URL, OpenAlexProvider
from app.providers.search import PaperSearchService, deduplicate_papers


def test_openalex_normalizes_metadata_and_reconstructs_abstract() -> None:
    payload = {"results": [{
        "id": "https://openalex.org/W123", "title": "Grounded generation",
        "doi": "https://doi.org/10.1234/example", "publication_year": 2024,
        "authorships": [{"author": {"display_name": "A. Researcher"}}],
        "abstract_inverted_index": {"Evidence": [0], "matters.": [1], "Retrieved": [2]},
        "best_oa_location": {"pdf_url": "https://papers.example/paper.pdf"},
        "primary_location": {"landing_page_url": "https://papers.example/paper"},
        "open_access": {"is_oa": True},
    }, {"id": "https://openalex.org/W124", "title": "Metadata only"}]}

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith(OPENALEX_URL)
        assert request.url.params["search"] == "grounded generation"
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        papers = OpenAlexProvider(client).search("grounded generation", 10)
    paper = papers[0]
    assert paper.paper_id == "openalex:W123"
    assert paper.authors == ["A. Researcher"]
    assert paper.abstract == "Evidence matters. Retrieved"
    assert paper.doi == "10.1234/example"
    assert paper.publication_year == 2024
    assert paper.full_text_available is True
    missing = papers[1]
    assert missing.abstract is None
    assert missing.doi is None
    assert missing.authors == []
    assert missing.full_text_available is False


def test_openalex_uses_optional_api_key_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"results": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert OpenAlexProvider(client).search("test", 1) == []


def test_arxiv_normalizes_atom_records_and_pdf_availability() -> None:
    xml = '''<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry><id>https://arxiv.org/abs/2401.00001v2</id><title> A careful paper </title>
        <summary>Summary of findings.</summary><published>2024-01-05T00:00:00Z</published>
        <author><name>First Author</name></author><arxiv:doi>10.5555/paper</arxiv:doi>
        <link title="pdf" type="application/pdf" href="https://arxiv.org/pdf/2401.00001v2" />
      </entry><entry><id>https://arxiv.org/abs/2401.00002</id><title>Metadata only</title>
        <published>2023-12-01T00:00:00Z</published></entry></feed>'''

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith(ARXIV_URL)
        assert "hallucination" in request.url.params["search_query"]
        return httpx.Response(200, text=xml)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        papers = ArxivProvider(client).search("hallucination", 10)
    assert papers[0].paper_id == "arxiv:2401.00001v2"
    assert papers[0].doi == "10.5555/paper"
    assert papers[0].full_text_available is True
    assert papers[1].publication_year == 2023
    assert papers[1].full_text_available is True  # arXiv records expose a PDF endpoint


def test_search_reports_partial_failures_and_merges_duplicate_provenance() -> None:
    class GoodProvider:
        name = "openalex"

        def search(self, query: str, limit: int):
            return [Paper(paper_id="oa:1", title="Same study", doi="10.1/a", provider="openalex", providers=["openalex"])]

    class FailingProvider:
        name = "arxiv"

        def search(self, query: str, limit: int):
            raise RuntimeError("provider down")

    response = PaperSearchService([GoodProvider(), FailingProvider()]).search("study")
    assert response.provider_errors == {"arxiv": "provider down"}
    assert len(response.papers) == 1
    duplicates = deduplicate_papers([
        Paper(paper_id="one", title="Same study", doi="10.1/a", provider="openalex", providers=["openalex"]),
        Paper(paper_id="two", title="Same study", doi="10.1/a", provider="arxiv", providers=["arxiv"], full_text_available=True),
    ])
    assert len(duplicates) == 1
    assert duplicates[0].paper_id == "two"
    assert duplicates[0].providers == ["openalex", "arxiv"]
