"""Collection-grounded research gaps, relationships, recommendations, and review drafts."""

from collections import Counter
from collections.abc import Sequence
import re
from typing import Literal

from pydantic import BaseModel, Field

from app.models import Paper, SearchResponse
from app.providers.search import deduplicate_papers
from app.qa import AnswerResponse, EvidenceCitation
from app.research_analysis import EvidenceAnalysisResponse, NOT_REPORTED, PaperComparison

WORD_RE = re.compile(r"[a-z0-9]+", re.I)
REPOSITORY_RE = re.compile(r"https?://(?:www\.)?(?:github\.com|gitlab\.com)/[\w.-]+/[\w.-]+", re.I)


def find_repository_link(text: str) -> str | None:
    match = REPOSITORY_RE.search(text)
    return match.group(0).rstrip(".,);") if match else None


class ResearchGap(BaseModel):
    gap_type: Literal["unanswered_question", "method_coverage", "dataset_coverage", "unobserved_combination", "recurring_limitation", "collection_coverage"]
    title: str
    description: str
    scope: Literal["current_collection"] = "current_collection"
    paper_ids: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    limitation: str


class PaperRelationship(BaseModel):
    source_paper_id: str
    target_paper_id: str
    relation_type: Literal["similar_objective", "similar_method", "shared_dataset", "agreement", "contradiction", "different_conditions"]
    explanation: str
    basis: Literal["reported_in_sources", "derived_from_reported_fields"]
    citation_ids: list[str] = Field(default_factory=list)


class CodeStatus(BaseModel):
    status: Literal["reported_in_source", "not_verified"]
    url: str | None = None
    citation_id: str | None = None


class PaperRecommendation(BaseModel):
    paper: Paper
    relevance_score: float
    reasons: list[str]
    code: CodeStatus


class ResearchIntelligenceResponse(BaseModel):
    question: str
    answer: AnswerResponse
    analysis: EvidenceAnalysisResponse
    gaps: list[ResearchGap]
    relationships: list[PaperRelationship]
    recommendations: list[PaperRecommendation]
    literature_review_markdown: str
    draft_notice: str = "AI-assisted literature review draft. Verify all statements and citations before using or sharing."
    recommendation_warnings: list[str] = Field(default_factory=list)


def analyze_research_gaps(answer: AnswerResponse, analysis: EvidenceAnalysisResponse) -> list[ResearchGap]:
    citations = {item.citation_id: item for item in answer.citations}
    comparisons = analysis.paper_comparisons
    gaps: list[ResearchGap] = []
    for verification in answer.verifications:
        if verification.classification not in {"Partially supported", "Unsupported"}:
            continue
        refs = [citations[item] for item in verification.citation_ids if item in citations]
        if not refs:
            continue
        gaps.append(ResearchGap(
            gap_type="unanswered_question", title="Question remains unresolved in this collection",
            description=f"The claim ‘{verification.claim_text}’ was classified as {verification.classification.lower()} by its cited passages. A focused follow-up question could test this claim more directly.",
            paper_ids=list(dict.fromkeys(item.paper_id for item in refs)), citation_ids=[item.citation_id for item in refs],
            limitation="This indicates incomplete support among retrieved collection passages; it does not establish a gap in the wider research field.",
        ))

    full_text_ids = {item.paper_id for item in answer.citations if item.source_type == "pdf_passage"}
    relevant = [item for item in comparisons if item.paper_id in full_text_ids]
    if relevant:
        for key, label, gap_type in (("method", "method", "method_coverage"), ("dataset", "dataset or evaluation setting", "dataset_coverage")):
            reported = [(item, item.fields.get(key)) for item in relevant]
            reported = [(paper, field) for paper, field in reported if field and field.value != NOT_REPORTED]
            counts = Counter(_normalize(field.value) for _, field in reported)
            if len(relevant) >= 2 and reported:
                rare = [field.value for _, field in reported if counts[_normalize(field.value)] == 1]
                if rare:
                    ids = [field.citation_id for paper, field in reported if field.value in rare and field.citation_id]
                    ids = list(dict.fromkeys(ids))
                    paper_ids = list(dict.fromkeys(paper.paper_id for paper, field in reported if field.value in rare))
                    if not ids:
                        continue
                    gaps.append(ResearchGap(
                        gap_type=gap_type, title=f"Limited {label} coverage in the retrieved collection",
                        description=f"{', '.join(dict.fromkeys(rare))} appears in only one of the {len(relevant)} compared full-text paper(s) with this field reported.",
                        paper_ids=paper_ids, citation_ids=ids,
                        limitation="This is a distribution in the current retrieved collection, not a statement about the whole field. Unreported values are excluded.",
                    ))
        reported_limitations = [(paper, paper.fields.get("limitations")) for paper in relevant]
        reported_limitations = [(paper, field) for paper, field in reported_limitations if field and field.value != NOT_REPORTED]
        clusters: dict[str, list[tuple[PaperComparison, object]]] = {}
        for paper, field in reported_limitations:
            key = _normalize(field.value)
            if key:
                clusters.setdefault(key, []).append((paper, field))
        for group in clusters.values():
            if len({paper.paper_id for paper, _ in group}) < 2:
                continue
            paper_ids = list(dict.fromkeys(paper.paper_id for paper, _ in group))
            citation_ids = list(dict.fromkeys(field.citation_id for _, field in group if field.citation_id))
            if citation_ids:
                gaps.append(ResearchGap(
                    gap_type="recurring_limitation", title="A limitation recurs across papers",
                    description=f"The same limitation is reported in {len(paper_ids)} papers: {group[0][1].value}",
                    paper_ids=paper_ids, citation_ids=citation_ids,
                    limitation="Only identical normalized limitation text is grouped; differently worded limitations may be missed.",
                ))

        methods = _field_values(relevant, "method")
        datasets = _field_values(relevant, "dataset")
        observed = {(_normalize(paper.fields["method"].value), _normalize(paper.fields["dataset"].value)): paper
                    for paper in relevant
                    if _reported_field(paper, "method") and _reported_field(paper, "dataset")}
        if len(methods) >= 2 and len(datasets) >= 2 and len(observed) >= 2:
            known = [(paper, paper.fields["method"], paper.fields["dataset"]) for paper in relevant
                     if _reported_field(paper, "method") and _reported_field(paper, "dataset")]
            # One carefully bounded example, backed by the studies reporting each half.
            missing = next(((method, dataset) for method in methods for dataset in datasets
                            if (_normalize(method), _normalize(dataset)) not in observed), None)
            if missing:
                refs = [field.citation_id for paper, method, dataset in known
                        if _normalize(method.value) == _normalize(missing[0]) or _normalize(dataset.value) == _normalize(missing[1])
                        for field in (method, dataset) if field.citation_id]
                paper_ids = [paper.paper_id for paper, method, dataset in known
                             if _normalize(method.value) == _normalize(missing[0]) or _normalize(dataset.value) == _normalize(missing[1])]
                if refs:
                    gaps.append(ResearchGap(
                        gap_type="unobserved_combination", title="An approach–dataset pairing is not observed here",
                        description=f"The collection includes ‘{missing[0]}’ and ‘{missing[1]}’, but no compared paper reports that pairing.",
                        paper_ids=list(dict.fromkeys(paper_ids)), citation_ids=list(dict.fromkeys(refs)),
                        limitation="This is only a missing pairing in the compared collection subset. It does not imply the pairing is absent from published research.",
                    ))

        missing_fields = [key for key in ("method", "dataset", "evaluation_metrics", "sample_or_population")
                          if any(not _reported_field(paper, key) for paper in relevant)]
        if missing_fields:
            missing_ids = [item.citation_id for item in answer.citations if item.paper_id in full_text_ids]
            gaps.append(ResearchGap(
                gap_type="collection_coverage", title="Some study details are not reported in retrieved passages",
                description=f"Comparison evidence is incomplete for: {', '.join(field.replace('_', ' ') for field in missing_fields)}.",
                paper_ids=list(full_text_ids), citation_ids=list(dict.fromkeys(missing_ids)),
                limitation="A field missing from retrieved passages may still appear elsewhere in the full paper; inspect the source before treating it as unreported by the study.",
            ))
    return gaps[:15]


def build_relationships(answer: AnswerResponse, analysis: EvidenceAnalysisResponse) -> list[PaperRelationship]:
    refs = {item.citation_id: item for item in answer.citations}
    relations: list[PaperRelationship] = []
    by_paper = {item.paper_id: item for item in analysis.paper_comparisons}
    paper_ids = list(by_paper)
    for index, left_id in enumerate(paper_ids):
        left = by_paper[left_id]
        for right_id in paper_ids[index + 1:]:
            right = by_paper[right_id]
            for field_key, relation_type in (("research_objective", "similar_objective"), ("method", "similar_method")):
                a, b = left.fields.get(field_key), right.fields.get(field_key)
                if a and b and a.citation_id and b.citation_id and a.value != NOT_REPORTED and b.value != NOT_REPORTED and _jaccard(a.value, b.value) >= .45:
                    relations.append(PaperRelationship(
                        source_paper_id=left_id, target_paper_id=right_id, relation_type=relation_type,
                        explanation=f"Both papers report similar {field_key.replace('_', ' ')} details: ‘{a.value}’ / ‘{b.value}’.",
                        basis="derived_from_reported_fields", citation_ids=list(dict.fromkeys(item for item in (a.citation_id, b.citation_id) if item)),
                    ))
            a, b = left.fields.get("dataset"), right.fields.get("dataset")
            if a and b and a.citation_id and b.citation_id and a.value != NOT_REPORTED and _normalize(a.value) == _normalize(b.value):
                relations.append(PaperRelationship(
                    source_paper_id=left_id, target_paper_id=right_id, relation_type="shared_dataset",
                    explanation=f"Both comparison records report the dataset ‘{a.value}’.", basis="reported_in_sources",
                    citation_ids=list(dict.fromkeys(item for item in (a.citation_id, b.citation_id) if item)),
                ))

    claims = [(claim, "agreement") for claim in answer.agreements] + [(claim, "contradiction") for claim in answer.disagreements]
    verification_by_claim = {(item.claim_text, tuple(item.citation_ids)): item for item in answer.verifications}
    for claim, kind in claims:
        sources = [refs[item] for item in claim.citation_ids if item in refs]
        ids = list(dict.fromkeys(item.paper_id for item in sources))
        if len(ids) < 2:
            continue
        verification = verification_by_claim.get((claim.text, tuple(claim.citation_ids)))
        labels = {item.classification for item in verification.source_assessments} if verification else set()
        if kind == "agreement" and not labels == {"Supported"}:
            continue
        if kind == "contradiction" and "Contradicted" not in labels:
            continue
        for first in range(len(ids)):
            for second in range(first + 1, len(ids)):
                relations.append(PaperRelationship(
                    source_paper_id=ids[first], target_paper_id=ids[second], relation_type=kind,
                    explanation=claim.text, basis="reported_in_sources",
                    citation_ids=list(dict.fromkeys(claim.citation_ids)),
                ))
    for note in analysis.comparability_notes:
        if len(note.paper_ids) == 2 and note.citation_ids and ("differ" in note.note or "cannot be assessed" in note.note):
            relations.append(PaperRelationship(
                source_paper_id=note.paper_ids[0], target_paper_id=note.paper_ids[1], relation_type="different_conditions",
                explanation=note.note, basis="derived_from_reported_fields", citation_ids=note.citation_ids,
            ))
    deduped: dict[tuple[str, str, str], PaperRelationship] = {}
    for relation in relations:
        pair = tuple(sorted((relation.source_paper_id, relation.target_paper_id)))
        key = (pair[0], pair[1], relation.relation_type)
        deduped.setdefault(key, relation)
    return list(deduped.values())


def recommend_papers(search: SearchResponse, question: str, *, year_from: int | None = None,
                     year_to: int | None = None, full_text_only: bool = False,
                     method: str | None = None, code_only: bool = False,
                     code_urls: dict[str, tuple[str, str]] | None = None) -> list[PaperRecommendation]:
    words = set(_tokens(question))
    candidates = deduplicate_papers(search.papers)
    recommendations: list[PaperRecommendation] = []
    code_urls = code_urls or {}
    for paper in candidates:
        if year_from and (paper.publication_year is None or paper.publication_year < year_from):
            continue
        if year_to and (paper.publication_year is None or paper.publication_year > year_to):
            continue
        if full_text_only and not paper.full_text_available:
            continue
        combined = f"{paper.title} {paper.abstract or ''}"
        if method and method.casefold() not in combined.casefold():
            continue
        paper_terms = set(_tokens(combined))
        overlap = words & paper_terms
        if not overlap:
            continue
        score = round(len(overlap) / max(len(words), 1), 3)
        reasons = [f"Matches {len(overlap)} of {len(words)} meaningful question terms in the title or abstract."]
        if year_from or year_to:
            reasons.append(f"Publication year {paper.publication_year} is within the requested range.")
        if full_text_only:
            reasons.append("A full-text link is available in the source metadata.")
        if method:
            reasons.append(f"The abstract or title mentions the requested method ‘{method}’. ")
        repo = code_urls.get(paper.paper_id)
        if code_only and not repo:
            continue
        if repo:
            reasons.append("A repository URL is cited in this paper's indexed text; the external repository contents were not independently checked.")
        code = CodeStatus(status="reported_in_source", url=repo[0], citation_id=repo[1]) if repo else CodeStatus(status="not_verified")
        recommendations.append(PaperRecommendation(paper=paper, relevance_score=score, reasons=reasons, code=code))
    return sorted(recommendations, key=lambda item: (-item.relevance_score, item.paper.publication_year or 0))


def build_literature_review(question: str, answer: AnswerResponse, gaps: Sequence[ResearchGap] = ()) -> str:
    citations = {item.citation_id: item for item in answer.citations}
    used_ids: set[str] = set()
    lines = ["# Literature review draft", "", f"**Research question:** {question}", "",
             "> AI-assisted draft. A researcher must review the source passages, verify interpretations, and edit before use.", "",
             "## Thematic synthesis", ""]
    themes = [("Individual paper findings", [claim for finding in answer.individual_findings for claim in finding.claims]),
              ("Cross-paper evidence", answer.overall_evidence), ("Findings that agree", answer.agreements),
              ("Contradictory findings", answer.disagreements), ("Limitations and unanswered questions", answer.limitations)]
    for title, claims in themes:
        lines.extend([f"### {title}", ""])
        if not claims:
            lines.extend(["No source-grounded items were returned for this section.", ""])
            continue
        for claim in claims:
            sources = [citations[item] for item in claim.citation_ids if item in citations]
            if not sources:
                continue
            used_ids.update(item.citation_id for item in sources)
            refs = ", ".join(_reference_link(item) for item in sources)
            lines.append(f"- {claim.text} ({claim.claim_type}; {refs})")
        lines.append("")
    lines.extend(["## Research gaps suggested by this collection", "",
                  "These candidates describe the available collection only, not the entire research field.", ""])
    for gap in gaps:
        sources = [citations[item] for item in gap.citation_ids if item in citations]
        if not sources:
            continue
        used_ids.update(item.citation_id for item in sources)
        refs = ", ".join(_reference_link(item) for item in sources)
        lines.append(f"- **{gap.title}:** {gap.description} Evidence: {refs} Limitation: {gap.limitation}")
    if not gaps:
        lines.append("No traceable gap suggestions were returned for this question.")
    lines.extend(["", "## References", ""])
    unique: dict[str, EvidenceCitation] = {}
    for citation_id in used_ids:
        source = citations[citation_id]
        unique.setdefault(source.paper_id, source)
    if not unique:
        lines.extend(["No cited references were available for this question.", ""])
    for item in sorted(unique.values(), key=lambda value: value.paper_title.casefold()):
        authors = ", ".join(item.authors) if item.authors else "Authors unavailable"
        year = str(item.publication_year) if item.publication_year else "Year unavailable"
        url = item.source_url or item.pdf_url
        suffix = f". [Original source]({url})" if url else ". No source URL was recorded."
        lines.append(f"- {authors} ({year}). *{item.paper_title}*{suffix}")
    return "\n".join(lines) + "\n"


def _reference_link(item: EvidenceCitation) -> str:
    label = f"{item.paper_title}, p. {item.page_number}" if item.page_number else f"{item.paper_title}, abstract"
    url = item.pdf_url or item.source_url
    if url and item.page_number and item.pdf_url:
        url += f"#page={item.page_number}"
    return f"[{label}]({url})" if url else label


def _field_values(comparisons: Sequence[PaperComparison], key: str) -> list[str]:
    return list(dict.fromkeys(item.fields[key].value for item in comparisons if _reported_field(item, key)))


def _reported_field(paper: PaperComparison, key: str) -> bool:
    return key in paper.fields and paper.fields[key].value != NOT_REPORTED


def _tokens(text: str) -> list[str]:
    return [word for word in WORD_RE.findall(text.casefold()) if word not in {"the", "and", "for", "with", "from", "that", "this", "using", "into", "based", "study", "paper", "research", "approach"}]


def _normalize(text: str) -> str:
    return " ".join(_tokens(text))


def _jaccard(left: str, right: str) -> float:
    a, b = set(_tokens(left)), set(_tokens(right))
    return len(a & b) / len(a | b) if a and b else 0
