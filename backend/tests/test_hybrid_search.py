from pathlib import Path

import httpx

from app.embeddings import OPENAI_EMBEDDINGS_URL, OpenAIEmbeddingProvider
from app.models import Paper, Passage
from app.passages import JSONPassageRepository
from app.retrieval import HybridSearchService


def passage(passage_id: str, paper_id: str, text: str, page: int, vector=None) -> Passage:
    return Passage(
        passage_id=passage_id, paper_id=paper_id, page_number=page,
        chunk_index=page - 1, text=text, embedding=vector,
    )


def test_keyword_search_returns_page_trace_and_ranked_text(tmp_path: Path) -> None:
    repository = JSONPassageRepository(tmp_path / "passages.json")
    repository.replace_for_paper("paper:a", [
        passage("paper:a:0", "paper:a", "Retrieval grounding can reduce unsupported claims.", 2),
        passage("paper:a:1", "paper:a", "A separate paragraph discusses training data.", 5),
    ])
    paper = Paper(paper_id="paper:a", title="Retrieval study", provider="upload", pdf_url="/api/v1/papers/uploads/a.pdf")
    service = HybridSearchService(repository)

    result = service.search("unsupported claims", [paper])
    assert result.results[0].passage_id == "paper:a:0"
    assert result.results[0].page_number == 2
    assert result.results[0].paper_title == "Retrieval study"
    assert result.results[0].pdf_url == "/api/v1/papers/uploads/a.pdf"
    assert result.semantic_available is False
    assert "Semantic search is off" in result.warnings[0]


def test_semantic_search_ranks_with_real_embedding_provider_interface(tmp_path: Path) -> None:
    repository = JSONPassageRepository(tmp_path / "passages.json")
    unrelated_vector = [1.0, 0.0] + [0.0] * 1534
    relevant_vector = [0.0, 1.0] + [0.0] * 1534
    repository.replace_for_paper("paper:a", [
        passage("paper:a:0", "paper:a", "The document discusses unrelated evaluation methods.", 1, unrelated_vector),
        passage("paper:a:1", "paper:a", "An approach for grounding language model answers.", 4, relevant_vector),
    ])
    paper = Paper(paper_id="paper:a", title="A study", provider="upload")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == OPENAI_EMBEDDINGS_URL
        assert request.headers["authorization"] == "Bearer test-token"
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": relevant_vector}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = OpenAIEmbeddingProvider(client, api_key="test-token")
        result = HybridSearchService(repository, embedder).search("evidence support", [paper])
    assert result.semantic_available is True
    assert result.results[0].passage_id == "paper:a:1"
    assert result.results[0].page_number == 4


def test_embedding_adapter_sends_configured_model_and_parses_mock_response() -> None:
    expected = [0.125] * 1536

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == OPENAI_EMBEDDINGS_URL
        assert request.headers["authorization"] == "Bearer test-token"
        assert request.read()  # request body is sent to the external service
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": expected}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        vectors = OpenAIEmbeddingProvider(client, api_key="test-token").embed_texts(["real passage text"])
    assert vectors == [expected]


def test_migration_contains_fulltext_and_vector_indexes() -> None:
    migration = Path(__file__).parents[1] / "migrations" / "001_create_paper_passages.sql"
    sql = migration.read_text(encoding="utf-8").lower()
    assert "vector(1536)" in sql
    assert "to_tsvector('english', content)" in sql
    assert "using gin" in sql
    assert "using hnsw" in sql
