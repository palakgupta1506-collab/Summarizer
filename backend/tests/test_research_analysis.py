import json

import httpx

from app.qa import AnswerResponse, ClaimVerification, EvidenceCitation, SourceAssessment
from app.models import Paper
from app.research_analysis import (
    COMPARISON_FIELDS,
    ComparisonProviderError,
    EvidenceStrength,
    OpenAIPaperComparisonExtractor,
    PaperComparison,
    RawComparisonResponse,
    ResearchEvidenceAnalysisService,
    analyze_comparability,
    assess_evidence_strength,
)


def _paper(paper_id: str, title: str = "Study", *, authors: list[str] | None = None, year: int | None = 2024) -> Paper:
    return Paper(
        paper_id=paper_id, title=title, authors=authors or [], publication_year=year,
        provider="upload", providers=["upload"],
    )


def _citation(paper_id: str, page: int = 2, text: str = "Methods used benchmark X and model Y.") -> EvidenceCitation:
    return EvidenceCitation(
        citation_id=f"{paper_id}:{page - 1}", passage_id=f"{paper_id}:{page - 1}",
        paper_id=paper_id, paper_title=f"Title {paper_id}", page_number=page,
        source_type="pdf_passage", exact_text=text,
    )


def _comparison(paper_id: str, *, reported: bool = True, dataset: str = "Benchmark X") -> PaperComparison:
    from app.research_analysis import ComparisonField

    fields = {name: ComparisonField() for name in COMPARISON_FIELDS}
    if reported:
        for name, value in {
            "research_objective": "Evaluate retrieval",
            "method": "Controlled comparison against baseline",
            "model": "Model Y",
            "dataset": dataset,
            "sample_or_population": "1,000 test prompts",
            "evaluation_metrics": "Hallucination rate and recall",
            "key_result": "The intervention reduced errors",
            "limitations": "Limited to one benchmark",
        }.items():
            fields[name] = ComparisonField(
                value=value, source_passage_id=f"{paper_id}:0", citation_id=f"{paper_id}:0",
                page_number=2, supporting_quote=value,
            )
    return PaperComparison(paper_id=paper_id, title=f"Title {paper_id}", fields=fields)


def _answer(citations: list[EvidenceCitation], classifications: list[str]) -> AnswerResponse:
    verifications = []
    for citation, classification in zip(citations, classifications, strict=True):
        verifications.append(ClaimVerification(
            claim_text="The method reduces errors.", claim_type="finding", citation_ids=[citation.citation_id],
            classification=classification, explanation="Assessment explanation.",
            source_assessments=[SourceAssessment(
                source_passage_id=citation.passage_id, classification=classification,
                explanation="Assessment explanation.",
            )],
        ))
    return AnswerResponse(
        question="Does retrieval reduce errors?", status="grounded", retrieval_mode="keyword",
        individual_findings=[], overall_evidence=[], agreements=[], disagreements=[], limitations=[],
        citations=citations, verifications=verifications, verification_status="complete",
    )


def test_comparison_extraction_validates_passage_ids_and_exact_quotes() -> None:
    paper = _paper("paper:a", authors=[], year=None)
    citation = _citation("paper:a", text="Objective: evaluate retrieval. Model: Model Y. Dataset: Benchmark X.")
    fields = {
        "research_objective": {"value": "Evaluate retrieval", "citation_id": citation.citation_id, "supporting_quote": "evaluate retrieval"},
        "method": {"value": "Not reported", "citation_id": None, "supporting_quote": None},
        "model": {"value": "Model Y", "citation_id": citation.citation_id, "supporting_quote": "Model: Model Y"},
        "dataset": {"value": "An invented dataset", "citation_id": "paper:wrong:0", "supporting_quote": "invented dataset"},
        "evaluation_metrics": {"value": "Hallucination rate", "citation_id": citation.citation_id, "supporting_quote": "no matching text"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert citation.citation_id in request.read().decode()
        output = RawComparisonResponse(papers=[{"paper_id": paper.paper_id, "fields": fields}])
        return httpx.Response(200, json={"status": "completed", "output": [{
            "type": "message", "content": [{"type": "output_text", "text": output.model_dump_json()}],
        }]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        comparisons = OpenAIPaperComparisonExtractor(client, api_key="test-key").extract([paper], [citation])
    comparison = comparisons[0]
    assert comparison.authors == []
    assert comparison.publication_year is None
    assert comparison.fields["research_objective"].source_passage_id == citation.passage_id
    assert comparison.fields["research_objective"].page_number == citation.page_number
    assert comparison.fields["model"].value == "Model Y"
    assert comparison.fields["dataset"].value == "Not reported"
    assert comparison.fields["evaluation_metrics"].value == "Not reported"
    assert set(comparison.fields) == set(COMPARISON_FIELDS)


def test_comparison_api_failure_does_not_fabricate_a_table() -> None:
    paper = _paper("paper:a")
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(503))) as client:
        extractor = OpenAIPaperComparisonExtractor(client, api_key="test-key")
        try:
            extractor.extract([paper], [_citation("paper:a")])
        except ComparisonProviderError as exc:
            assert "failed" in str(exc)
        else:
            raise AssertionError("Provider failure should not be treated as a successful extraction.")


def test_missing_fields_are_explicit_and_comparability_does_not_infer_causation() -> None:
    notes = analyze_comparability([_comparison("paper:a", dataset="Dataset A"), _comparison("paper:b", dataset="Dataset B")])
    note = notes[0].note
    assert "dataset" in note
    assert "should not be compared" in note
    assert "caused" not in note

    missing = analyze_comparability([_comparison("paper:a", reported=False), _comparison("paper:b")])[0]
    assert "cannot be assessed" in missing.note
    assert "dataset" in missing.note


def test_evidence_strength_is_insufficient_for_abstract_only_sources() -> None:
    citation = EvidenceCitation(
        citation_id="abstract:paper:a", passage_id="abstract:paper:a", paper_id="paper:a",
        paper_title="Abstract study", source_type="abstract", exact_text="The abstract reports a result.",
    )
    answer = _answer([citation], ["Supported"])
    strength = assess_evidence_strength(answer, [_comparison("paper:a")])
    assert strength.rating == "Insufficient"
    assert any("No full-text passages" in reason for reason in strength.reasons)


def test_strength_requires_multiple_quality_dimensions_not_paper_count_alone() -> None:
    citations = [_citation(f"paper:{letter}") for letter in "abc"]
    answer = _answer(citations, ["Supported", "Supported", "Supported"])
    comparisons = [_comparison(f"paper:{letter}", reported=False) for letter in "abc"]

    strength = assess_evidence_strength(answer, comparisons)
    assert strength.rating == "Limited"
    assert any("not a strength score by itself" in reason for reason in strength.reasons)
    assert strength.factors["study_design"].endswith("not formally graded.")
    assert strength.disclaimer.startswith("Analytical aid only")


def test_complete_consistent_comparable_studies_can_reach_strong_with_reasons() -> None:
    citations = [_citation(f"paper:{letter}") for letter in "abc"]
    answer = _answer(citations, ["Supported", "Supported", "Supported"])
    comparisons = [_comparison(f"paper:{letter}") for letter in "abc"]

    strength = assess_evidence_strength(answer, comparisons)
    assert strength.rating == "Strong"
    assert strength.status == "evaluated"
    assert len(strength.reasons) >= 6


def test_conflicting_studies_lower_strength_and_are_not_hidden() -> None:
    citations = [_citation("paper:a"), _citation("paper:b")]
    answer = _answer(citations, ["Supported", "Contradicted"])
    comparisons = [_comparison("paper:a"), _comparison("paper:b")]

    strength = assess_evidence_strength(answer, comparisons)
    assert strength.rating == "Limited"
    assert "1 contradicting passage assessment" in strength.factors["contradictions"]
