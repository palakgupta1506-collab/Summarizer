"""Traceable paper comparison and transparent evidence-strength assessment."""

from collections.abc import Sequence
from typing import Literal, Protocol
import json
import os

import httpx
from pydantic import BaseModel, Field

from app.qa import AnswerResponse, EvidenceCitation, RESPONSES_URL, DEFAULT_CHAT_MODEL
from app.models import Paper

COMPARISON_FIELDS = (
    "research_objective", "method", "model", "dataset", "sample_or_population",
    "evaluation_metrics", "key_result", "limitations",
)
NOT_REPORTED = "Not reported"


class ComparisonField(BaseModel):
    value: str = NOT_REPORTED
    source_passage_id: str | None = None
    citation_id: str | None = None
    page_number: int | None = None
    supporting_quote: str | None = None


class PaperComparison(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = None
    source_url: str | None = None
    fields: dict[str, ComparisonField]


class RawComparisonField(BaseModel):
    value: str = NOT_REPORTED
    citation_id: str | None = None
    supporting_quote: str | None = None


class RawPaperComparison(BaseModel):
    paper_id: str
    fields: dict[str, RawComparisonField] = Field(default_factory=dict)


class RawComparisonResponse(BaseModel):
    papers: list[RawPaperComparison] = Field(default_factory=list)


class ComparisonProviderError(RuntimeError):
    """Paper field extraction failed or could not be matched to source passages."""


class PaperComparisonExtractor(Protocol):
    def extract(self, papers: Sequence[Paper], evidence: Sequence[EvidenceCitation]) -> list[PaperComparison]: ...


class OpenAIPaperComparisonExtractor:
    """LLM extraction baseline. Each non-empty field must quote its source passage."""

    def __init__(self, client: httpx.Client, api_key: str | None = None, model: str | None = None) -> None:
        self.client = client
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.model = model or os.getenv("OPENAI_VERIFICATION_MODEL") or os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)

    def extract(self, papers: Sequence[Paper], evidence: Sequence[EvidenceCitation]) -> list[PaperComparison]:
        if not papers or not evidence:
            return []
        if not self.api_key:
            raise ComparisonProviderError("OPENAI_API_KEY is not configured for paper comparison.")
        evidence_by_paper: dict[str, list[EvidenceCitation]] = {}
        for item in evidence:
            evidence_by_paper.setdefault(item.paper_id, []).append(item)
        requested_papers = [paper for paper in papers if paper.paper_id in evidence_by_paper]
        payload = {
            "papers": [
                {
                    "paper_id": paper.paper_id,
                    "passages": [
                        {"citation_id": item.citation_id, "section": item.section_heading, "page_number": item.page_number, "text": item.exact_text}
                        for item in evidence_by_paper[paper.paper_id]
                    ],
                }
                for paper in requested_papers
            ]
        }
        instructions = (
            "Extract a concise comparison table using ONLY the provided passages. For each paper, fill research_objective, "
            "method, model, dataset, sample_or_population, evaluation_metrics, key_result, and limitations. Never infer an "
            "experimental detail from the title or general knowledge. For every reported value, include citation_id copied "
            "from the passage and supporting_quote as an exact verbatim substring of that passage. If a field is absent from "
            "the supplied passages, return value 'Not reported' with citation_id and supporting_quote set to null. Output JSON "
            "with a papers array; each item has paper_id and fields, where fields maps each field name to value, citation_id, "
            "and supporting_quote."
        )
        try:
            response = self.client.post(
                RESPONSES_URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "instructions": instructions,
                    "input": json.dumps(payload, ensure_ascii=False),
                    "text": {"format": {"type": "json_object"}},
                },
            )
            response.raise_for_status()
            response_data = response.json()
            if response_data.get("status") != "completed":
                raise ComparisonProviderError("Paper comparison extraction did not complete.")
            content = next((
                item.get("text")
                for message in response_data.get("output", []) if message.get("type") == "message"
                for item in message.get("content", []) if item.get("type") == "output_text"
            ), None)
            if not content:
                raise ComparisonProviderError("Paper comparison returned no structured output.")
            raw = RawComparisonResponse.model_validate_json(content)
            raw_by_paper = {item.paper_id: item for item in raw.papers}
            evidence_by_id = {item.citation_id: item for item in evidence}
            results: list[PaperComparison] = []
            for paper in requested_papers:
                fields: dict[str, ComparisonField] = {}
                raw_fields = raw_by_paper.get(paper.paper_id)
                for field_name in COMPARISON_FIELDS:
                    raw_field = raw_fields.fields.get(field_name) if raw_fields else None
                    fields[field_name] = _verified_comparison_field(raw_field, paper.paper_id, evidence_by_id)
                results.append(PaperComparison(
                    paper_id=paper.paper_id, title=paper.title, authors=paper.authors,
                    publication_year=paper.publication_year,
                    source_url=str(paper.source_url) if paper.source_url else None,
                    fields=fields,
                ))
            return results
        except ComparisonProviderError:
            raise
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise ComparisonProviderError(f"Paper comparison extraction failed: {exc}") from exc


def _verified_comparison_field(
    raw: RawComparisonField | None,
    paper_id: str,
    evidence_by_id: dict[str, EvidenceCitation],
) -> ComparisonField:
    if raw is None or raw.value.strip().casefold() == NOT_REPORTED.casefold():
        return ComparisonField()
    source = evidence_by_id.get(raw.citation_id or "")
    if source is None or source.paper_id != paper_id or not raw.supporting_quote:
        return ComparisonField()
    normalize = lambda text: " ".join(text.casefold().split())
    quote = normalize(raw.supporting_quote)
    if not quote or quote not in normalize(source.exact_text):
        return ComparisonField()
    return ComparisonField(
        value=raw.value.strip(),
        source_passage_id=source.passage_id,
        citation_id=source.citation_id,
        page_number=source.page_number,
        supporting_quote=raw.supporting_quote,
    )


class EvidenceStrength(BaseModel):
    rating: Literal["Strong", "Moderate", "Limited", "Insufficient"] | None
    status: Literal["evaluated", "unavailable"]
    reasons: list[str]
    factors: dict[str, str]
    disclaimer: str = "Analytical aid only; not a formal systematic-review grade or proof of truth."


class ComparabilityNote(BaseModel):
    paper_ids: list[str]
    note: str
    citation_ids: list[str] = Field(default_factory=list)


class EvidenceAnalysisResponse(BaseModel):
    answer: AnswerResponse
    evidence_strength: EvidenceStrength
    paper_comparisons: list[PaperComparison] = Field(default_factory=list)
    comparison_status: Literal["complete", "unavailable", "not_applicable"]
    comparability_notes: list[ComparabilityNote] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ResearchEvidenceAnalysisService:
    def __init__(self, comparison_extractor: PaperComparisonExtractor) -> None:
        self.comparison_extractor = comparison_extractor

    def analyze(self, answer: AnswerResponse, papers: Sequence[Paper]) -> EvidenceAnalysisResponse:
        if answer.status == "insufficient_evidence" or not answer.citations:
            strength = EvidenceStrength(
                rating="Insufficient", status="evaluated",
                reasons=["No relevant passages or abstracts were retrieved for this question."],
                factors={"directness": "No relevant source passages were available."},
            )
            return EvidenceAnalysisResponse(
                answer=answer, evidence_strength=strength, paper_comparisons=[],
                comparison_status="not_applicable", comparability_notes=[],
            )
        if answer.verification_status != "complete":
            strength = EvidenceStrength(
                rating=None, status="unavailable",
                reasons=["Claim verification did not complete, so evidence strength was not rated."],
                factors={"verification": "No claim-support labels are available."},
            )
            return EvidenceAnalysisResponse(
                answer=answer, evidence_strength=strength, paper_comparisons=[],
                comparison_status="not_applicable", comparability_notes=[],
                warnings=["Study comparison and strength assessment require completed claim verification."],
            )
        by_id = {paper.paper_id: paper for paper in papers}
        used_papers = [by_id[paper_id] for paper_id in dict.fromkeys(item.paper_id for item in answer.citations) if paper_id in by_id]
        warnings: list[str] = []
        try:
            comparisons = self.comparison_extractor.extract(used_papers, answer.citations)
            comparison_status: Literal["complete", "unavailable", "not_applicable"] = "complete"
        except ComparisonProviderError as exc:
            comparisons = []
            comparison_status = "unavailable"
            warnings.append(f"Paper comparison could not be completed: {exc}")
        strength = (
            EvidenceStrength(
                rating=None, status="unavailable",
                reasons=["Paper comparison fields could not be extracted, so design quality and comparability were not rated."],
                factors={"comparison": "Required extracted study fields are unavailable."},
            )
            if comparison_status == "unavailable"
            else assess_evidence_strength(answer, comparisons)
        )
        notes = analyze_comparability(comparisons)
        return EvidenceAnalysisResponse(
            answer=answer, evidence_strength=strength, paper_comparisons=comparisons,
            comparison_status=comparison_status, comparability_notes=notes, warnings=warnings,
        )


def assess_evidence_strength(answer: AnswerResponse, comparisons: Sequence[PaperComparison]) -> EvidenceStrength:
    citations = answer.citations
    fulltext = [item for item in citations if item.source_type == "pdf_passage"]
    abstract = [item for item in citations if item.source_type == "abstract"]
    source_assessments = [item for verification in answer.verifications for item in verification.source_assessments]
    counts = {label: sum(item.classification == label for item in source_assessments) for label in (
        "Supported", "Partially supported", "Unsupported", "Contradicted", "Insufficient evidence",
    )}
    fulltext_papers = {item.paper_id for item in fulltext}
    comparisons_by_id = {item.paper_id: item for item in comparisons}
    relevant_comparisons = [comparisons_by_id[item] for item in fulltext_papers if item in comparisons_by_id]
    method_reported = sum(_reported(item, "method") for item in relevant_comparisons)
    dataset_reported = sum(_reported(item, "dataset") for item in relevant_comparisons)
    sample_reported = sum(_reported(item, "sample_or_population") for item in relevant_comparisons)
    metrics_reported = sum(_reported(item, "evaluation_metrics") for item in relevant_comparisons)
    limitations_reported = sum(_reported(item, "limitations") for item in relevant_comparisons)
    directly_comparable = _has_comparable_setup(relevant_comparisons)
    reasons = [
        f"Full-text evidence: {len(fulltext_papers)} paper(s); {len({item.paper_id for item in abstract})} abstract-only record(s).",
        f"Claim-to-passage checks: {counts['Supported']} supported, {counts['Partially supported']} partial, {counts['Unsupported']} unsupported, {counts['Insufficient evidence']} insufficient-evidence, {counts['Contradicted']} contradicted.",
        f"Study design visibility: method details reported for {method_reported}/{len(relevant_comparisons)} full-text paper(s); this does not independently grade study quality.",
        f"Sample and dataset context: sample/population reported for {sample_reported}/{len(relevant_comparisons)} and dataset for {dataset_reported}/{len(relevant_comparisons)} full-text paper(s).",
        f"Comparability: evaluation metrics reported for {metrics_reported}/{len(relevant_comparisons)}; shared setup dimensions {'are' if directly_comparable else 'are not established'} in the extracted fields.",
        f"Limitations: stated for {limitations_reported}/{len(relevant_comparisons)} full-text paper(s).",
        "Paper count is used only as a minimum coverage condition; it is not a strength score by itself.",
    ]
    factors = {
        "study_design": f"Method detail coverage {method_reported}/{len(relevant_comparisons)}; design quality itself is not formally graded.",
        "consistency": f"{counts['Contradicted']} cited passage(s) contradict claims; {counts['Partially supported']} are partial.",
        "directness": f"{counts['Supported']} passage(s) directly support claims; {counts['Unsupported'] + counts['Insufficient evidence']} are unsupported or insufficient.",
        "sample_dataset_limits": f"Sample/population {sample_reported}/{len(relevant_comparisons)}; dataset {dataset_reported}/{len(relevant_comparisons)}.",
        "comparability": "Reported setups share key values." if directly_comparable else "The retrieved fields do not establish comparable experimental setups.",
        "full_text": f"{len(fulltext_papers)} full-text paper(s), {len({item.paper_id for item in abstract})} abstract-only record(s).",
        "contradictions": f"{counts['Contradicted']} contradicting passage assessment(s).",
    }
    if not fulltext:
        rating: Literal["Strong", "Moderate", "Limited", "Insufficient"] = "Insufficient"
        reasons.insert(0, "No full-text passages were available to evaluate the claims.")
    elif counts["Supported"] == 0 and counts["Partially supported"] == 0:
        rating = "Limited" if counts["Contradicted"] else "Insufficient"
        reasons.insert(0, "The retrieved full text did not directly support the answer claims.")
    elif (
        len(fulltext_papers) >= 3 and counts["Supported"] > 0 and counts["Partially supported"] == 0
        and counts["Unsupported"] == 0 and counts["Contradicted"] == 0
        and method_reported == len(relevant_comparisons) and dataset_reported == len(relevant_comparisons)
        and sample_reported == len(relevant_comparisons) and metrics_reported == len(relevant_comparisons)
        and limitations_reported == len(relevant_comparisons) and directly_comparable
    ):
        rating = "Strong"
    elif (
        len(fulltext_papers) >= 2 and counts["Contradicted"] == 0 and directly_comparable
        and method_reported >= 2 and metrics_reported >= 2 and counts["Supported"] > 0
    ):
        rating = "Moderate"
    else:
        rating = "Limited"
        reasons.insert(0, "Important evidence-quality or comparability details are missing or mixed.")
    return EvidenceStrength(rating=rating, status="evaluated", reasons=reasons, factors=factors)


def analyze_comparability(comparisons: Sequence[PaperComparison]) -> list[ComparabilityNote]:
    if len(comparisons) < 2:
        return [ComparabilityNote(
            paper_ids=[item.paper_id for item in comparisons],
            note="At least two papers with retrieved evidence are needed for a cross-study comparison.",
        )] if comparisons else []
    notes: list[ComparabilityNote] = []
    for left_index, left in enumerate(comparisons):
        for right in comparisons[left_index + 1:]:
            differences: list[str] = []
            unknown: list[str] = []
            citation_ids: list[str] = []
            for field_name in ("model", "dataset", "evaluation_metrics", "sample_or_population", "method"):
                first, second = left.fields.get(field_name, ComparisonField()), right.fields.get(field_name, ComparisonField())
                if first.value == NOT_REPORTED or second.value == NOT_REPORTED:
                    unknown.append(field_name.replace("_", " "))
                elif " ".join(first.value.casefold().split()) != " ".join(second.value.casefold().split()):
                    differences.append(field_name.replace("_", " "))
                citation_ids.extend(item for item in (first.citation_id, second.citation_id) if item)
            parts: list[str] = []
            if differences:
                parts.append(f"Reported setups differ in {', '.join(differences)}. Results should not be compared as if those conditions were identical.")
            if unknown:
                parts.append(f"Direct comparability cannot be assessed for {', '.join(unknown)} because the retrieved passages do not report both values.")
            if not parts:
                parts.append("The retrieved passages report matching values for the compared setup fields; matching metadata does not establish equivalent study quality.")
            notes.append(ComparabilityNote(paper_ids=[left.paper_id, right.paper_id], note=" ".join(parts), citation_ids=list(dict.fromkeys(citation_ids))))
    return notes


def _reported(comparison: PaperComparison, key: str) -> bool:
    return comparison.fields.get(key, ComparisonField()).value != NOT_REPORTED


def _has_comparable_setup(comparisons: Sequence[PaperComparison]) -> bool:
    if len(comparisons) < 2:
        return False
    for left_index, left in enumerate(comparisons):
        for right in comparisons[left_index + 1:]:
            common = 0
            for key in ("model", "dataset", "evaluation_metrics"):
                a, b = left.fields.get(key, ComparisonField()).value, right.fields.get(key, ComparisonField()).value
                if a != NOT_REPORTED and b != NOT_REPORTED:
                    common += 1
                    if " ".join(a.casefold().split()) != " ".join(b.casefold().split()):
                        break
            else:
                if common >= 2:
                    return True
    return False
