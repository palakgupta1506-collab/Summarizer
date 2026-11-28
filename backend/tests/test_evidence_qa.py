from pathlib import Path
import json

import httpx
import pytest

from app.api.papers import AnswerRequest, answer_question
from app.library import PaperLibrary
from app.models import Paper, Passage
from app.passages import JSONPassageRepository
from app.qa import (
    RESPONSES_URL,
    AnswerProviderError,
    EvidenceCitation,
    EvidenceAnswerService,
    GeneratedAnswer,
    OpenAIAnswerProvider,
)
from app.retrieval import HybridSearchService


def _paper(paper_id: str, title: str, *, abstract: str | None = None, year: int = 2024) -> Paper:
    return Paper(
        paper_id=paper_id, title=title, authors=["A. Researcher"], abstract=abstract,
        publication_year=year, provider="arxiv", providers=["arxiv"],
        source_url=f"https://arxiv.org/abs/{paper_id.split(':')[-1]}",
    )


def _passage(paper_id: str, index: int, text: str, page: int) -> Passage:
    return Passage(
        passage_id=f"{paper_id}:{index}", paper_id=paper_id, page_number=page,
        chunk_index=index, section_heading="Results", text=text,
    )


def _service(tmp_path: Path, answer: GeneratedAnswer, papers: list[Paper]) -> EvidenceAnswerService:
    repository = JSONPassageRepository(tmp_path / "passages.json")
    repository.replace_for_paper("paper:alpha", [
        _passage("paper:alpha", 0, "Retrieval augmented generation reduced unsupported language model claims in the authors' experiment.", 3),
    ])
    repository.replace_for_paper("paper:beta", [
        _passage("paper:beta", 0, "The tested retrieval approach did not significantly reduce hallucinations on the clinical benchmark.", 7),
    ])

    class FakeAnswerProvider:
        def generate(self, question, evidence):
            self.received = list(evidence)
            return answer

    return EvidenceAnswerService(HybridSearchService(repository), FakeAnswerProvider(), retrieval_limit=12)


def test_multi_paper_answer_maps_claims_to_exact_retrieved_citations(tmp_path: Path) -> None:
    papers = [_paper("paper:alpha", "Retrieval study"), _paper("paper:beta", "Clinical study")]
    response = _service(tmp_path, GeneratedAnswer(
        individual_findings=[
            {"paper_id": "paper:alpha", "claims": [{"text": "The experiment reported a reduction.", "claim_type": "finding", "citation_ids": ["paper:alpha:0"], "supporting_quotes": {"paper:alpha:0": "reduced unsupported language model claims"}}]},
            {"paper_id": "paper:beta", "claims": [{"text": "The clinical benchmark showed no significant reduction.", "claim_type": "finding", "citation_ids": ["paper:beta:0"], "supporting_quotes": {"paper:beta:0": "did not significantly reduce hallucinations"}}]},
        ],
        overall_evidence=[{"text": "Results differ across the two tested settings.", "claim_type": "interpretation", "citation_ids": ["paper:alpha:0", "paper:beta:0"], "supporting_quotes": {"paper:alpha:0": "reduced unsupported language model claims", "paper:beta:0": "did not significantly reduce hallucinations"}}],
        disagreements=[{"text": "The reported effect differed by setting.", "claim_type": "interpretation", "citation_ids": ["paper:alpha:0", "paper:beta:0"], "supporting_quotes": {"paper:alpha:0": "reduced unsupported language model claims", "paper:beta:0": "did not significantly reduce hallucinations"}}],
        limitations=[{"text": "These excerpts do not establish a general effect.", "claim_type": "interpretation", "citation_ids": ["paper:alpha:0", "paper:beta:0"], "supporting_quotes": {"paper:alpha:0": "in the authors' experiment", "paper:beta:0": "on the clinical benchmark"}}],
    ), papers)

    result = response.answer("What did retrieval change?", papers)
    assert result.status == "grounded"
    assert len(result.individual_findings) == 2
    assert {item.paper_id for item in result.citations} == {"paper:alpha", "paper:beta"}
    assert {item.page_number for item in result.citations} == {3, 7}
    assert all(item.exact_text for item in result.citations)
    assert len(result.disagreements) == 1


def test_fabricated_passage_ids_and_cross_paper_citations_are_removed(tmp_path: Path) -> None:
    papers = [_paper("paper:alpha", "Retrieval study"), _paper("paper:beta", "Clinical study")]
    service = _service(tmp_path, GeneratedAnswer(
        individual_findings=[
            {"paper_id": "paper:alpha", "claims": [{"text": "Invented claim.", "claim_type": "finding", "citation_ids": ["made-up-id"], "supporting_quotes": {"made-up-id": "claim"}}]},
            {"paper_id": "paper:unknown", "claims": [{"text": "Unknown paper claim.", "claim_type": "finding", "citation_ids": ["paper:alpha:0"], "supporting_quotes": {"paper:alpha:0": "reduced unsupported"}}]},
            {"paper_id": "paper:alpha", "claims": [{"text": "Misattributed claim.", "claim_type": "finding", "citation_ids": ["paper:beta:0"], "supporting_quotes": {"paper:beta:0": "did not significantly"}}]},
        ],
        overall_evidence=[
            {"text": "A claim with one real and one invented source.", "claim_type": "finding", "citation_ids": ["paper:alpha:0", "not-retrieved"], "supporting_quotes": {"paper:alpha:0": "reduced unsupported", "not-retrieved": "claim"}},
            {"text": "A claim unsupported by its retrieved source.", "claim_type": "finding", "citation_ids": ["paper:alpha:0"], "supporting_quotes": {"paper:alpha:0": "the study proved universal safety"}},
        ],
    ), papers)

    result = service.answer("What did retrieval change?", papers)
    assert result.individual_findings == []
    assert result.overall_evidence == []
    assert result.citations == []
    assert result.status == "insufficient_evidence"
    assert any("matched retrieved evidence" in warning for warning in result.warnings)


def test_no_relevant_evidence_returns_insufficient_without_calling_model(tmp_path: Path) -> None:
    repository = JSONPassageRepository(tmp_path / "passages.json")
    repository.replace_for_paper("paper:a", [_passage("paper:a", 0, "Quantum optics uses photon interferometry.", 2)])

    class ShouldNotRun:
        def generate(self, question, evidence):
            raise AssertionError("The model must not be asked to answer without retrieved evidence.")

    result = EvidenceAnswerService(HybridSearchService(repository), ShouldNotRun()).answer(
        "How do language models reduce hallucinations?", [_paper("paper:a", "Optics study")],
    )
    assert result.status == "insufficient_evidence"
    assert result.citations == []
    assert "did not ask the model" in result.warnings[-1]


def test_abstract_only_evidence_is_explicitly_labeled_and_has_no_fake_page(tmp_path: Path) -> None:
    papers = [_paper(
        "paper:abstract", "Abstract-only study",
        abstract="The study evaluates retrieval augmentation to reduce hallucinations in language model answers.",
    )]

    class AbstractAnswer:
        def generate(self, question, evidence):
            assert evidence[0].source_type == "abstract"
            return GeneratedAnswer(overall_evidence=[{
                "text": "The abstract reports evaluation of retrieval augmentation.",
                "claim_type": "finding",
                "citation_ids": ["abstract:paper:abstract"],
                "supporting_quotes": {"abstract:paper:abstract": "evaluates retrieval augmentation"},
            }])

    result = EvidenceAnswerService(HybridSearchService(JSONPassageRepository(tmp_path / "empty.json")), AbstractAnswer()).answer(
        "Does retrieval reduce hallucinations in language models?", papers,
    )
    assert result.status == "abstract_based"
    assert result.retrieval_mode == "abstract_keyword"
    assert result.citations[0].source_type == "abstract"
    assert result.citations[0].page_number is None
    assert any("Abstract-based answer" in warning for warning in result.warnings)


def test_missing_credentials_fail_closed_when_relevant_evidence_exists(tmp_path: Path) -> None:
    repository = JSONPassageRepository(tmp_path / "passages.json")
    paper = _paper("paper:a", "Retrieval study")
    repository.replace_for_paper("paper:a", [_passage("paper:a", 0, "Retrieval augmentation reduced hallucination rates.", 1)])

    class MissingCredentials:
        def generate(self, question, evidence):
            raise AnswerProviderError("OPENAI_API_KEY is not configured.")

    with pytest.raises(AnswerProviderError, match="OPENAI_API_KEY"):
        EvidenceAnswerService(HybridSearchService(repository), MissingCredentials()).answer("What reduced hallucination?", [paper])


def test_openai_answer_provider_uses_mocked_response_and_configured_model() -> None:
    payload = {
        "individual_findings": [],
        "overall_evidence": [{"text": "The excerpt reports a measured reduction.", "claim_type": "finding", "citation_ids": ["paper:a:0"], "supporting_quotes": {"paper:a:0": "Measured reduction."}}],
        "disagreements": [], "limitations": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == RESPONSES_URL
        assert request.headers["authorization"] == "Bearer test-key"
        body = request.read().decode()
        assert '"model":"test-model"' in body
        assert "paper:a:0" in body
        assert '"format":{"type":"json_object"}' in body
        return httpx.Response(200, json={"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(payload)}]}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        generated = OpenAIAnswerProvider(client, api_key="test-key", model="test-model").generate(
            "What happened?", [
                EvidenceCitation(
                    citation_id="paper:a:0", passage_id="paper:a:0", paper_id="paper:a",
                    paper_title="A study", page_number=1, source_type="pdf_passage", exact_text="Measured reduction.",
                )
            ],
        )
    assert generated.overall_evidence[0].citation_ids == ["paper:a:0"]


def test_openai_answer_provider_reports_rate_limit_without_unsupported_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Slow down"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIAnswerProvider(client, api_key="test-key")
        with pytest.raises(AnswerProviderError, match="Answer generation failed"):
            provider.generate("Question", [])


def test_empty_provider_credentials_raise_before_network_call() -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda request: pytest.fail("network must not be called"))) as client:
        provider = OpenAIAnswerProvider(client, api_key="")
        with pytest.raises(AnswerProviderError, match="OPENAI_API_KEY"):
            provider.generate("Question", [])


def test_answer_route_returns_structured_cited_response(tmp_path: Path) -> None:
    library = PaperLibrary(tmp_path / "library.json")
    paper = _paper("paper:alpha", "Retrieval study")
    library.add(paper)
    passage_repository = JSONPassageRepository(tmp_path / "passages.json")
    passage_repository.replace_for_paper("paper:alpha", [
        _passage("paper:alpha", 0, "Retrieval augmentation reduced hallucination rates in this experiment.", 4),
    ])

    class AnswerModel:
        def generate(self, question, evidence):
            return GeneratedAnswer(overall_evidence=[{
                "text": "The experiment reported reduced hallucination rates.",
                "claim_type": "finding",
                "citation_ids": [evidence[0].citation_id],
                "supporting_quotes": {evidence[0].citation_id: "reduced hallucination rates"},
            }])

    service = EvidenceAnswerService(HybridSearchService(passage_repository), AnswerModel())
    response = answer_question(AnswerRequest(question="What reduced hallucination rates?", retrieval_limit=5), library, service)

    assert response.status == "grounded"
    assert response.overall_evidence[0].citation_ids == ["paper:alpha:0"]
    assert response.citations[0].exact_text.startswith("Retrieval augmentation")
    assert response.citations[0].page_number == 4
