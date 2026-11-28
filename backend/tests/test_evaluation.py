from pathlib import Path

import httpx
import pytest

from app.evaluation import (
    EvaluationProviderError,
    EvidenceCheckInput,
    EvaluationBatch,
    OpenAIClaimEvidenceEvaluator,
    RawEvidenceCheck,
)
from app.ml.runtime import SciFactClaimEvidenceEvaluator
from app.models import Paper, Passage
from app.passages import JSONPassageRepository
from app.qa import EvidenceAnswerService, GeneratedAnswer
from app.retrieval import HybridSearchService


def _input(index: int = 0) -> EvidenceCheckInput:
    return EvidenceCheckInput(
        claim="The intervention reduced error rates across all hospitals.",
        claim_type="finding",
        source_passage_id=f"paper:test:{index}",
        passage_text="The intervention reduced error rates in one hospital's pilot study.",
        paper_id="paper:test",
        paper_title="Pilot study",
        authors=["A. Researcher"],
        publication_year=2025,
        page_number=4,
        section_heading="Results",
        source_type="pdf_passage",
    )


@pytest.mark.parametrize("label", ["Supported", "Partially supported", "Unsupported", "Contradicted"])
def test_llm_evaluator_returns_structured_classification_and_context(label: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode()
        assert "one hospital's pilot study" in body
        assert "paper:test:0" in body
        assert "all hospitals" in body
        return httpx.Response(200, json={"status": "completed", "output": [{
            "type": "message", "content": [{"type": "output_text", "text": EvaluationBatch(evaluations=[{
                "item_index": 0, "classification": label, "explanation": "The pilot is narrower than the claim."
            }]).model_dump_json()}],
        }]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = OpenAIClaimEvidenceEvaluator(client, api_key="test-key", model="test-evaluator").evaluate([_input()])
    assert result[0].classification == label
    assert result[0].explanation


def test_evaluator_rejects_missing_or_duplicate_task_mappings() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "completed", "output": [{
            "type": "message", "content": [{"type": "output_text", "text": EvaluationBatch(evaluations=[
                {"item_index": 0, "classification": "Supported", "explanation": "One result."},
                {"item_index": 0, "classification": "Unsupported", "explanation": "Duplicate index."},
            ]).model_dump_json()}],
        }]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        evaluator = OpenAIClaimEvidenceEvaluator(client, api_key="test-key")
        with pytest.raises(EvaluationProviderError, match="missing or duplicate"):
            evaluator.evaluate([_input(0), _input(1)])


def test_evaluator_api_failures_are_not_converted_to_unsupported() -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(429))) as client:
        with pytest.raises(EvaluationProviderError, match="Claim verification failed"):
            OpenAIClaimEvidenceEvaluator(client, api_key="test-key").evaluate([_input()])


def test_existing_quote_presence_does_not_determine_claim_support(tmp_path: Path) -> None:
    paper = Paper(paper_id="paper:test", title="Pilot study", authors=["A. Researcher"], provider="upload", pdf_url="/paper.pdf")
    repository = JSONPassageRepository(tmp_path / "passages.json")
    passage_text = "The intervention reduced error rates in one hospital's pilot study."
    repository.replace_for_paper("paper:test", [Passage(
        passage_id="paper:test:0", paper_id="paper:test", page_number=4,
        chunk_index=0, text=passage_text,
    )])

    class AnswerModel:
        def generate(self, question, evidence):
            return GeneratedAnswer(overall_evidence=[{
                "text": "The intervention reduced errors in every hospital.",
                "claim_type": "finding",
                "citation_ids": ["paper:test:0"],
                "supporting_quotes": {"paper:test:0": "reduced error rates"},
            }])

    class Verifier:
        def evaluate(self, inputs):
            assert inputs[0].source_passage_id == "paper:test:0"
            assert inputs[0].page_number == 4
            return [RawEvidenceCheck(
                classification="Partially supported",
                explanation="The passage reports one hospital's pilot, not all hospitals.",
            )]

    result = EvidenceAnswerService(HybridSearchService(repository), AnswerModel(), Verifier()).answer(
        "Did the intervention reduce errors?", [paper],
    )
    assert result.verification_status == "complete"
    assert len(result.verifications) == 1
    assert result.verifications[0].classification == "Partially supported"
    assert result.verifications[0].source_assessments[0].source_passage_id == "paper:test:0"
    assert result.verifications[0].source_assessments[0].confidence_score is None


def test_conflicting_source_assessments_aggregate_to_partially_supported(tmp_path: Path) -> None:
    repository = JSONPassageRepository(tmp_path / "passages.json")
    repository.replace_for_paper("paper:alpha", [Passage(
        passage_id="paper:alpha:0", paper_id="paper:alpha", page_number=1,
        chunk_index=0, text="Retrieval reduced unsupported claims in the experiment.",
    )])
    repository.replace_for_paper("paper:beta", [Passage(
        passage_id="paper:beta:0", paper_id="paper:beta", page_number=2,
        chunk_index=0, text="Retrieval did not reduce unsupported claims in the benchmark.",
    )])
    papers = [
        Paper(paper_id="paper:alpha", title="Positive study", provider="upload"),
        Paper(paper_id="paper:beta", title="Null study", provider="upload"),
    ]

    class AnswerModel:
        def generate(self, question, evidence):
            return GeneratedAnswer(overall_evidence=[{
                "text": "Tests report different effects across settings.",
                "claim_type": "interpretation",
                "citation_ids": ["paper:alpha:0", "paper:beta:0"],
                "supporting_quotes": {
                    "paper:alpha:0": "reduced unsupported claims",
                    "paper:beta:0": "did not reduce unsupported claims",
                },
            }])

    class Verifier:
        def evaluate(self, inputs):
            return [
                RawEvidenceCheck(classification="Supported", explanation="Supports a reduction."),
                RawEvidenceCheck(classification="Contradicted", explanation="Reports no reduction."),
            ]

    result = EvidenceAnswerService(HybridSearchService(repository), AnswerModel(), Verifier()).answer(
        "Did retrieval reduce unsupported claims?", papers,
    )
    assert result.verifications[0].classification == "Partially supported"
    assert {item.classification for item in result.verifications[0].source_assessments} == {"Supported", "Contradicted"}


def test_verifier_failure_leaves_support_status_unassigned(tmp_path: Path) -> None:
    repository = JSONPassageRepository(tmp_path / "passages.json")
    passage = Passage(passage_id="paper:test:0", paper_id="paper:test", page_number=1, chunk_index=0, text="Treatment improved recall.")
    repository.replace_for_paper("paper:test", [passage])
    paper = Paper(paper_id="paper:test", title="A study", provider="upload")

    class AnswerModel:
        def generate(self, question, evidence):
            return GeneratedAnswer(overall_evidence=[{
                "text": "The treatment improved recall.", "claim_type": "finding",
                "citation_ids": ["paper:test:0"], "supporting_quotes": {"paper:test:0": "improved recall"},
            }])

    class FailingVerifier:
        def evaluate(self, inputs):
            raise EvaluationProviderError("Verifier service timed out.")

    result = EvidenceAnswerService(HybridSearchService(repository), AnswerModel(), FailingVerifier()).answer(
        "Did treatment improve recall?", [paper],
    )
    assert result.verification_status == "unavailable"
    assert result.verifications == []
    assert any("no support labels were assigned" in warning for warning in result.warnings)


def test_scifact_three_way_label_survives_existing_citation_pipeline(tmp_path: Path) -> None:
    repository = JSONPassageRepository(tmp_path / "passages.json")
    text = "The available evidence does not answer whether the treatment improves survival."
    repository.replace_for_paper("paper:test", [Passage(
        passage_id="paper:test:0", paper_id="paper:test", page_number=8, chunk_index=0, text=text,
    )])
    paper = Paper(paper_id="paper:test", title="A paper", provider="upload")

    class AnswerModel:
        def generate(self, question, evidence):
            return GeneratedAnswer(overall_evidence=[{
                "text": "The evidence is insufficient to determine the survival effect.",
                "claim_type": "interpretation", "citation_ids": ["paper:test:0"],
                "supporting_quotes": {"paper:test:0": "does not answer whether"},
            }])

    class TrainedModel:
        def predict(self, inputs):
            assert len(inputs) == 1
            return ["Insufficient evidence"]

    result = EvidenceAnswerService(
        HybridSearchService(repository), AnswerModel(), SciFactClaimEvidenceEvaluator(TrainedModel()),
    ).answer("Is survival improved?", [paper])
    assert result.verification_status == "complete"
    assert result.verifications[0].classification == "Insufficient evidence"
    assert result.verifications[0].source_assessments[0].source_passage_id == "paper:test:0"
