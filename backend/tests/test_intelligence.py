from app.intelligence import (
    analyze_research_gaps,
    build_literature_review,
    build_relationships,
    ResearchGap,
    recommend_papers,
)
from app.api.papers import ResearchIntelligenceRequest, research_intelligence
from app.models import Paper, SearchResponse
from app.providers.search import SearchUnavailable
from app.qa import (
    AnswerResponse,
    ClaimVerification,
    EvidenceCitation,
    EvidenceClaim,
    PaperFinding,
    SourceAssessment,
)
from app.research_analysis import (
    ComparabilityNote,
    ComparisonField,
    EvidenceAnalysisResponse,
    EvidenceStrength,
    PaperComparison,
)


def _paper(paper_id: str, title: str, year: int | None = 2023, abstract: str | None = None,
           full_text: bool = True, code_url: str | None = None) -> Paper:
    return Paper(
        paper_id=paper_id, title=title, authors=[], publication_year=year,
        abstract=abstract, provider="openalex", full_text_available=full_text,
        source_url=code_url or f"https://example.org/{paper_id}",
    )


def _citation(paper_id: str, idx: int = 0, text: str = "The study used retrieval with benchmark X.") -> EvidenceCitation:
    return EvidenceCitation(
        citation_id=f"{paper_id}:{idx}", passage_id=f"{paper_id}:{idx}", paper_id=paper_id,
        paper_title=f"Study {paper_id}", authors=["A. Author"], publication_year=2023,
        page_number=4, source_type="pdf_passage", exact_text=text,
        pdf_url=f"https://example.org/{paper_id}.pdf", source_url=f"https://example.org/{paper_id}",
    )


def _comparison(paper_id: str, method: str = "retrieval augmentation", dataset: str = "Benchmark X",
                limitation: str = "Limited to English prompts") -> PaperComparison:
    values = {
        "research_objective": "Evaluate hallucination reduction",
        "method": method,
        "model": "Model A",
        "dataset": dataset,
        "sample_or_population": "1,000 prompts",
        "evaluation_metrics": "Hallucination rate",
        "key_result": "Rate decreased",
        "limitations": limitation,
    }
    fields = {
        key: ComparisonField(value=value, citation_id=f"{paper_id}:0", source_passage_id=f"{paper_id}:0",
                             page_number=4, supporting_quote=value)
        for key, value in values.items()
    }
    return PaperComparison(paper_id=paper_id, title=f"Study {paper_id}", fields=fields)


def _answer(citations: list[EvidenceCitation] | None = None) -> AnswerResponse:
    citations = citations or []
    return AnswerResponse(
        question="Does retrieval reduce hallucinations?", status="grounded" if citations else "insufficient_evidence",
        retrieval_mode="keyword" if citations else "none", individual_findings=[], overall_evidence=[],
        agreements=[], disagreements=[], limitations=[], citations=citations,
    )


def _analysis(answer: AnswerResponse, comparisons: list[PaperComparison] | None = None) -> EvidenceAnalysisResponse:
    return EvidenceAnalysisResponse(
        answer=answer,
        evidence_strength=EvidenceStrength(rating="Limited", status="evaluated", reasons=[], factors={}),
        paper_comparisons=comparisons or [], comparison_status="complete", comparability_notes=[],
    )


def test_gap_finder_handles_empty_and_small_collections_without_field_wide_claims() -> None:
    assert analyze_research_gaps(_answer(), _analysis(_answer())) == []
    citation = _citation("paper:one")
    answer = _answer([citation]).model_copy(update={
        "verifications": [ClaimVerification(
            claim_text="Retrieval prevents hallucinations in all settings.", claim_type="finding",
            citation_ids=[citation.citation_id], classification="Partially supported",
            explanation="Evidence is narrower.", source_assessments=[SourceAssessment(
                source_passage_id=citation.passage_id, classification="Partially supported", explanation="One benchmark only.",
            )],
        )],
    })
    gaps = analyze_research_gaps(answer, _analysis(answer))
    assert gaps[0].gap_type == "unanswered_question"
    assert gaps[0].citation_ids == [citation.citation_id]
    assert gaps[0].scope == "current_collection"
    assert "does not establish a gap in the wider" in gaps[0].limitation


def test_gap_finder_identifies_sparse_coverage_repeated_limitations_and_missing_pairings() -> None:
    citations = [_citation(f"paper:{i}") for i in range(3)]
    answer = _answer(citations)
    comparisons = [
        _comparison("paper:0", "retrieval augmentation", "Benchmark X"),
        _comparison("paper:1", "retrieval augmentation", "Benchmark Y"),
        _comparison("paper:2", "prompting", "Benchmark Y"),
    ]
    gaps = analyze_research_gaps(answer, _analysis(answer, comparisons))
    kinds = {item.gap_type for item in gaps}
    assert "method_coverage" in kinds
    assert "dataset_coverage" in kinds
    assert "unobserved_combination" in kinds
    assert "recurring_limitation" in kinds
    assert all(item.citation_ids and item.scope == "current_collection" for item in gaps)


def test_recommendations_rank_relevance_and_apply_year_fulltext_method_and_verified_code_filters() -> None:
    papers = [
        _paper("p1", "Retrieval augmentation for hallucination reduction", 2024,
               "Retrieval method for hallucination reduction", True),
        _paper("p2", "Prompting for language model calibration", 2022, "Prompting methods", False),
        _paper("p3", "Unrelated robotics", 2025, "Robot control", True),
    ]
    search = SearchResponse(query="retrieval hallucination", papers=papers, providers_searched=["openalex"])
    results = recommend_papers(search, "retrieval hallucination reduction", year_from=2023,
                               full_text_only=True, method="retrieval", code_urls={"p1": ("https://github.com/lab/project", "p1:0")})
    assert [item.paper.paper_id for item in results] == ["p1"]
    assert results[0].relevance_score > 0
    assert any("full-text" in reason for reason in results[0].reasons)
    assert results[0].code.status == "reported_in_source"
    assert results[0].code.citation_id == "p1:0"
    assert recommend_papers(search, "retrieval hallucination reduction", code_only=True, code_urls={}) == []


def test_shared_topic_does_not_create_unverified_agreement_relationship() -> None:
    answer = _answer([_citation("p1"), _citation("p2")])
    comparison = [_comparison("p1"), _comparison("p2")]
    links = build_relationships(answer, _analysis(answer, comparison))
    assert all(item.relation_type not in {"agreement", "contradiction"} for item in links)


def test_agreement_relationship_requires_independently_supported_claim() -> None:
    citations = [_citation("p1"), _citation("p2")]
    claim = EvidenceClaim(text="Both report lower error rates.", claim_type="finding",
                          citation_ids=["p1:0", "p2:0"], supporting_quotes={"p1:0": "lower", "p2:0": "lower"})
    answer = _answer(citations).model_copy(update={
        "agreements": [claim],
        "verifications": [ClaimVerification(
            claim_text=claim.text, claim_type=claim.claim_type, citation_ids=claim.citation_ids,
            classification="Supported", explanation="Both sources support the statement.", source_assessments=[
                SourceAssessment(source_passage_id="p1:0", classification="Supported", explanation="Lower rate reported."),
                SourceAssessment(source_passage_id="p2:0", classification="Supported", explanation="Lower rate reported."),
            ],
        )],
    })
    links = build_relationships(answer, _analysis(answer, [_comparison("p1"), _comparison("p2")]))
    agreement = next(item for item in links if item.relation_type == "agreement")
    assert agreement.citation_ids == ["p1:0", "p2:0"]


def test_code_link_extraction_accepts_only_known_repository_hosts() -> None:
    from app.intelligence import find_repository_link

    assert find_repository_link("Code: https://github.com/group/project.") == "https://github.com/group/project"
    assert find_repository_link("See https://example.org/code") is None


def test_intelligence_endpoint_orchestrates_export_and_real_discovery_results() -> None:
    candidate = _paper("candidate:1", "Retrieval reduces hallucination", 2024,
                       "Retrieval methods reduce hallucinations in language models.")

    class Library:
        def list(self):
            return []

    class PassageStore:
        def get_for_paper(self, paper_id):
            return []

    class AnswerService:
        def answer(self, question, papers, limit):
            return _answer()

    class AnalysisService:
        def analyze(self, answer, papers):
            return _analysis(answer)

    class Discovery:
        def search(self, query, limit):
            return SearchResponse(query=query, papers=[candidate], providers_searched=["openalex"])

    result = research_intelligence(
        ResearchIntelligenceRequest(question="How does retrieval reduce hallucinations?"),
        Library(), PassageStore(), AnswerService(), AnalysisService(), Discovery(),
    )
    assert result.recommendations[0].paper.paper_id == candidate.paper_id
    assert result.gaps == []
    assert "AI-assisted literature review draft" in result.draft_notice
    assert "## References" in result.literature_review_markdown
    assert "No cited references" in result.literature_review_markdown


def test_intelligence_endpoint_surfaces_discovery_failure_without_fake_recommendations() -> None:
    class Library:
        def list(self):
            return []

    class PassageStore:
        def get_for_paper(self, paper_id):
            return []

    class AnswerService:
        def answer(self, question, papers, limit):
            return _answer()

    class AnalysisService:
        def analyze(self, answer, papers):
            return _analysis(answer)

    class Discovery:
        def search(self, query, limit):
            raise SearchUnavailable("providers offline")

    result = research_intelligence(
        ResearchIntelligenceRequest(question="Question?"),
        Library(), PassageStore(), AnswerService(), AnalysisService(), Discovery(),
    )
    assert result.recommendations == []
    assert "discovery sources failed" in result.recommendation_warnings[0]


def test_contradictory_papers_are_mapped_only_with_verified_source_ids() -> None:
    citations = [_citation("p1"), _citation("p2")]
    claim = EvidenceClaim(text="The studies report different effects.", claim_type="interpretation",
                          citation_ids=["p1:0", "p2:0"], supporting_quotes={"p1:0": "x", "p2:0": "y"})
    answer = _answer(citations).model_copy(update={
        "disagreements": [claim],
        "verifications": [ClaimVerification(
            claim_text=claim.text, claim_type=claim.claim_type, citation_ids=claim.citation_ids,
            classification="Partially supported", explanation="Effects differ.", source_assessments=[
                SourceAssessment(source_passage_id="p1:0", classification="Supported", explanation="Positive effect."),
                SourceAssessment(source_passage_id="p2:0", classification="Contradicted", explanation="No effect."),
            ],
        )],
    })
    links = build_relationships(answer, _analysis(answer, [_comparison("p1"), _comparison("p2")]))
    conflict = next(item for item in links if item.relation_type == "contradiction")
    assert {conflict.source_paper_id, conflict.target_paper_id} == {"p1", "p2"}
    assert set(conflict.citation_ids) == {"p1:0", "p2:0"}


def test_literature_review_export_only_references_actual_cited_papers() -> None:
    citation = _citation("p1")
    claim = EvidenceClaim(text="Retrieval was tested on benchmark X.", claim_type="finding",
                          citation_ids=[citation.citation_id], supporting_quotes={citation.citation_id: "benchmark X"})
    answer = _answer([citation]).model_copy(update={
        "individual_findings": [PaperFinding(paper_id="p1", claims=[claim])],
        "overall_evidence": [claim],
    })
    gap = ResearchGap(
        gap_type="unanswered_question", title="Follow-up in this collection", description="A narrow test is needed.",
        paper_ids=["p1"], citation_ids=[citation.citation_id], limitation="Only the saved papers were considered.",
    )
    draft = build_literature_review(answer.question, answer, [gap])
    assert "AI-assisted draft" in draft
    assert "Research question" in draft
    assert "Study p1" in draft
    assert "https://example.org/p1" in draft
    assert "fake-paper" not in draft
    assert "Thematic synthesis" in draft
    assert "Research gaps suggested by this collection" in draft
    assert "Follow-up in this collection" in draft


def test_missing_metadata_is_rendered_as_not_reported_in_candidate_gaps() -> None:
    citation = _citation("p1")
    answer = _answer([citation])
    comparison = PaperComparison(paper_id="p1", title="Study p1", fields={
        "method": ComparisonField(), "dataset": ComparisonField(),
        "evaluation_metrics": ComparisonField(), "sample_or_population": ComparisonField(),
    })
    gaps = analyze_research_gaps(answer, _analysis(answer, [comparison]))
    assert any(item.gap_type == "collection_coverage" for item in gaps)
