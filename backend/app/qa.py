"""Evidence retrieval and citation-constrained question answering."""

from collections.abc import Sequence
from typing import Literal, Protocol
import json
import math
import os
import re

import httpx
from pydantic import BaseModel, Field

from app.embeddings import EmbeddingProvider
from app.evaluation import ClaimEvidenceEvaluator, EvaluationProviderError, EvidenceCheckInput
from app.models import Paper
from app.retrieval import HybridSearchService

RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_CHAT_MODEL = "gpt-6.2-astra"
WORD_PATTERN = re.compile(r"[\w]+", re.UNICODE)
STOP_WORDS = {"about", "after", "against", "among", "and", "are", "been", "between", "could", "does", "from", "have", "into", "more", "most", "that", "their", "these", "this", "those", "through", "using", "what", "when", "where", "which", "while", "with", "would", "your", "paper", "papers", "research", "study", "studies"}


class EvidenceCitation(BaseModel):
    citation_id: str
    passage_id: str
    paper_id: str
    paper_title: str
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = None
    page_number: int | None = None
    section_heading: str | None = None
    source_type: Literal["pdf_passage", "abstract"]
    exact_text: str
    pdf_url: str | None = None
    source_url: str | None = None


class EvidenceClaim(BaseModel):
    text: str
    claim_type: Literal["finding", "interpretation", "speculation"]
    citation_ids: list[str] = Field(min_length=1)
    supporting_quotes: dict[str, str] = Field(min_length=1)


class PaperFinding(BaseModel):
    paper_id: str
    claims: list[EvidenceClaim] = Field(default_factory=list)


class GeneratedAnswer(BaseModel):
    individual_findings: list[PaperFinding] = Field(default_factory=list)
    overall_evidence: list[EvidenceClaim] = Field(default_factory=list)
    agreements: list[EvidenceClaim] = Field(default_factory=list)
    disagreements: list[EvidenceClaim] = Field(default_factory=list)
    limitations: list[EvidenceClaim] = Field(default_factory=list)


class SourceAssessment(BaseModel):
    source_passage_id: str
    classification: Literal["Supported", "Partially supported", "Unsupported", "Contradicted", "Insufficient evidence"]
    explanation: str
    confidence_score: None = None


class ClaimVerification(BaseModel):
    claim_text: str
    claim_type: Literal["finding", "interpretation", "speculation"]
    citation_ids: list[str]
    classification: Literal["Supported", "Partially supported", "Unsupported", "Contradicted", "Insufficient evidence"]
    explanation: str
    source_assessments: list[SourceAssessment]


class AnswerResponse(BaseModel):
    question: str
    status: Literal["grounded", "abstract_based", "insufficient_evidence"]
    retrieval_mode: Literal["hybrid", "keyword", "abstract_keyword", "none"]
    individual_findings: list[PaperFinding]
    overall_evidence: list[EvidenceClaim]
    agreements: list[EvidenceClaim] = Field(default_factory=list)
    disagreements: list[EvidenceClaim]
    limitations: list[EvidenceClaim]
    citations: list[EvidenceCitation]
    verifications: list[ClaimVerification] = Field(default_factory=list)
    verification_status: Literal["complete", "unavailable", "not_applicable"] = "not_applicable"
    warnings: list[str] = Field(default_factory=list)


class AnswerProviderError(RuntimeError):
    """LLM provider is missing configuration or could not return a usable answer."""


class AnswerProvider(Protocol):
    def generate(self, question: str, evidence: Sequence[EvidenceCitation]) -> GeneratedAnswer: ...


class OpenAIAnswerProvider:
    def __init__(self, client: httpx.Client, api_key: str | None = None, model: str | None = None) -> None:
        self.client = client
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.model = model or os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)

    def generate(self, question: str, evidence: Sequence[EvidenceCitation]) -> GeneratedAnswer:
        if not self.api_key:
            raise AnswerProviderError("OPENAI_API_KEY is not configured. Add a key to enable evidence-grounded answers.")
        evidence_payload = [
            {
                "citation_id": item.citation_id,
                "paper_id": item.paper_id,
                "paper_title": item.paper_title,
                "authors": item.authors,
                "publication_year": item.publication_year,
                "page_number": item.page_number,
                "source_type": item.source_type,
                "exact_text": item.exact_text,
            }
            for item in evidence
        ]
        system_prompt = (
            "You are an academic evidence synthesizer. Use ONLY the supplied evidence excerpts. "
            "Do not use general knowledge, invent findings, references, methods, or quotations. "
            "Every factual sentence must be an individual claim object with citation_ids copied exactly "
            "from the evidence. Separate each paper's own report from collection-level synthesis. "
            "Report disagreement only when retrieved excerpts support genuinely different conclusions, and mention "
            "method differences only when stated in evidence. Label interpretations/speculation explicitly and cite "
            "their basis. If evidence does not answer a point, say so in limitations. Do not infer evidence strength "
            "from the number of papers. Return JSON with exactly these top-level arrays: "
            "individual_findings (objects with paper_id and claims), overall_evidence, agreements, disagreements, limitations. "
            "Use agreements only when at least two distinct papers report a compatible result; cite evidence from each. "
            "Every claim is an object with text, citation_ids, and supporting_quotes. supporting_quotes is an object "
            "mapping every cited ID to an exact verbatim substring copied from that evidence excerpt. "
            "Every claim also has claim_type, one of finding, interpretation, or speculation. "
            "For example: {\"text\":\"...\",\"claim_type\":\"finding\",\"citation_ids\":[\"paper:1\"],\"supporting_quotes\":{\"paper:1\":\"exact excerpt\"}}. "
            "Use empty arrays when evidence does not support a section. "
            "Do not write prose outside this JSON structure."
        )
        user_prompt = json.dumps({"question": question, "evidence": evidence_payload}, ensure_ascii=False)
        try:
            response = self.client.post(
                RESPONSES_URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "instructions": system_prompt,
                    "input": user_prompt,
                    "text": {"format": {"type": "json_object"}},
                },
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") != "completed":
                raise AnswerProviderError("Answer provider did not complete the response.")
            output_items = payload.get("output", [])
            content = next((
                item.get("text")
                for output_item in output_items if output_item.get("type") == "message"
                for item in output_item.get("content", []) if item.get("type") == "output_text"
            ), None)
            if not content:
                raise AnswerProviderError("Answer provider returned no structured text output.")
            return GeneratedAnswer.model_validate_json(content)
        except AnswerProviderError:
            raise
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise AnswerProviderError(f"Answer generation failed: {exc}") from exc


class EvidenceAnswerService:
    def __init__(
        self,
        retrieval: HybridSearchService,
        answer_provider: AnswerProvider | None,
        evidence_evaluator: ClaimEvidenceEvaluator | None = None,
        retrieval_limit: int = 12,
        per_paper_limit: int = 4,
    ) -> None:
        self.retrieval = retrieval
        self.answer_provider = answer_provider
        self.evidence_evaluator = evidence_evaluator
        self.retrieval_limit = retrieval_limit
        self.per_paper_limit = per_paper_limit

    def answer(self, question: str, papers: Sequence[Paper], limit: int | None = None) -> AnswerResponse:
        query = question.strip()
        use_limit = min(max(1, limit or self.retrieval_limit), 40)
        search_result = self.retrieval.search(query, papers, use_limit * 3)
        evidence: list[EvidenceCitation] = []
        seen_text: set[tuple[str, str]] = set()
        per_paper: dict[str, int] = {}
        for hit in search_result.results:
            normalized_text = " ".join(hit.text.casefold().split())
            duplicate_key = (hit.paper_id, normalized_text)
            if not normalized_text or duplicate_key in seen_text:
                continue
            if per_paper.get(hit.paper_id, 0) >= self.per_paper_limit:
                continue
            paper = next((item for item in papers if item.paper_id == hit.paper_id), None)
            if paper is None:
                continue
            seen_text.add(duplicate_key)
            per_paper[hit.paper_id] = per_paper.get(hit.paper_id, 0) + 1
            evidence.append(EvidenceCitation(
                citation_id=hit.passage_id,
                passage_id=hit.passage_id,
                paper_id=hit.paper_id,
                paper_title=paper.title,
                authors=paper.authors,
                publication_year=paper.publication_year,
                page_number=hit.page_number,
                section_heading=hit.section_heading,
                source_type="pdf_passage",
                exact_text=hit.text,
                pdf_url=hit.pdf_url,
                source_url=str(hit.source_url) if hit.source_url else None,
            ))
            if len(evidence) >= use_limit:
                break

        retrieval_mode: Literal["hybrid", "keyword", "abstract_keyword", "none"] = (
            "hybrid" if search_result.semantic_available else "keyword"
        )
        if not evidence:
            evidence = _search_abstracts(query, papers, use_limit)
            if evidence:
                retrieval_mode = "abstract_keyword"
        warnings = list(search_result.warnings)
        if evidence and all(item.source_type == "abstract" for item in evidence):
            warnings.append("Abstract-based answer: the matching library records have no retrieved PDF passages.")
        if not evidence:
            warnings.append("No relevant passages or matching abstracts were found. The system did not ask the model to answer.")
            return AnswerResponse(
                question=query, status="insufficient_evidence", retrieval_mode="none",
                individual_findings=[], overall_evidence=[], agreements=[], disagreements=[], limitations=[], citations=[], warnings=warnings,
            )
        if self.answer_provider is None:
            raise AnswerProviderError("OPENAI_API_KEY is not configured. Evidence was found, but answer generation is unavailable.")
        generated = self.answer_provider.generate(query, evidence)
        allowed = {citation.citation_id: citation for citation in evidence}
        clean_findings: list[PaperFinding] = []
        for finding in generated.individual_findings:
            if finding.paper_id not in {citation.paper_id for citation in evidence}:
                continue
            valid_claims = [
                claim for claim in finding.claims
                if _claim_has_valid_support(claim, allowed, finding.paper_id)
            ]
            if valid_claims:
                clean_findings.append(PaperFinding(paper_id=finding.paper_id, claims=valid_claims))
        clean_overall = _claims_with_valid_citations(generated.overall_evidence, allowed)
        clean_agreements = [
            claim for claim in _claims_with_valid_citations(generated.agreements, allowed)
            if len({allowed[citation_id].paper_id for citation_id in claim.citation_ids}) > 1
        ]
        clean_disagreements = [
            claim for claim in _claims_with_valid_citations(generated.disagreements, allowed)
            if len({allowed[citation_id].paper_id for citation_id in claim.citation_ids}) > 1
        ]
        clean_limitations = _claims_with_valid_citations(generated.limitations, allowed)
        cited_ids = {
            citation_id
            for finding in clean_findings for claim in finding.claims for citation_id in claim.citation_ids
        }
        cited_ids.update(citation_id for group in (clean_overall, clean_agreements, clean_disagreements, clean_limitations) for claim in group for citation_id in claim.citation_ids)
        citations = [item for item in evidence if item.citation_id in cited_ids]
        if not cited_ids:
            warnings.append("The model returned no claims with citations that matched retrieved evidence; no answer was shown.")
        status: Literal["grounded", "abstract_based", "insufficient_evidence"] = (
            "abstract_based" if evidence and all(item.source_type == "abstract" for item in evidence) else "grounded"
        )
        if not any((clean_findings, clean_overall, clean_agreements, clean_disagreements, clean_limitations)):
            status = "insufficient_evidence"
        verifications: list[ClaimVerification] = []
        verification_status: Literal["complete", "unavailable", "not_applicable"] = "not_applicable"
        surviving_claims = [
            claim for finding in clean_findings for claim in finding.claims
        ] + clean_overall + clean_agreements + clean_disagreements + clean_limitations
        if surviving_claims:
            if self.evidence_evaluator is None:
                verification_status = "unavailable"
                warnings.append("Citation traceability passed, but claim support verification is unavailable; no support labels were assigned.")
            else:
                try:
                    source_by_id = {item.citation_id: item for item in citations}
                    tasks: list[EvidenceCheckInput] = []
                    claim_task_indexes: list[list[int]] = []
                    for claim in surviving_claims:
                        indexes: list[int] = []
                        for citation_id in claim.citation_ids:
                            source = source_by_id[citation_id]
                            indexes.append(len(tasks))
                            tasks.append(EvidenceCheckInput(
                                claim=claim.text,
                                claim_type=claim.claim_type,
                                source_passage_id=source.passage_id,
                                passage_text=source.exact_text,
                                paper_id=source.paper_id,
                                paper_title=source.paper_title,
                                authors=source.authors,
                                publication_year=source.publication_year,
                                page_number=source.page_number,
                                section_heading=source.section_heading,
                                source_type=source.source_type,
                            ))
                        claim_task_indexes.append(indexes)
                    checks = self.evidence_evaluator.evaluate(tasks)
                    if len(checks) != len(tasks):
                        raise EvaluationProviderError("The verifier did not return one assessment per claim-source pair.")
                    for claim, indexes in zip(surviving_claims, claim_task_indexes, strict=True):
                        source_assessments = [
                            SourceAssessment(
                                source_passage_id=tasks[index].source_passage_id,
                                classification=checks[index].classification,
                                explanation=checks[index].explanation,
                            )
                            for index in indexes
                        ]
                        verifications.append(_combine_source_assessments(claim, source_assessments))
                    verification_status = "complete"
                except (EvaluationProviderError, ValueError, KeyError) as exc:
                    verification_status = "unavailable"
                    verifications = []
                    warnings.append(f"Citation traceability passed, but claim support verification failed; no support labels were assigned. {exc}")
        return AnswerResponse(
            question=query, status=status, retrieval_mode=retrieval_mode,
            individual_findings=clean_findings, overall_evidence=clean_overall, agreements=clean_agreements,
            disagreements=clean_disagreements, limitations=clean_limitations,
            citations=citations, verifications=verifications, verification_status=verification_status, warnings=warnings,
        )


def _claims_with_valid_citations(claims: Sequence[EvidenceClaim], allowed: dict[str, EvidenceCitation]) -> list[EvidenceClaim]:
    return [claim for claim in claims if _claim_has_valid_support(claim, allowed)]


def _combine_source_assessments(claim: EvidenceClaim, assessments: list[SourceAssessment]) -> ClaimVerification:
    labels = {item.classification for item in assessments}
    if labels == {"Supported"}:
        classification = "Supported"
    elif labels == {"Contradicted"}:
        classification = "Contradicted"
    elif labels == {"Unsupported"}:
        classification = "Unsupported"
    elif labels == {"Insufficient evidence"}:
        classification = "Insufficient evidence"
    else:
        classification = "Partially supported"
    explanations = "; ".join(
        f"{assessment.source_passage_id}: {assessment.classification} — {assessment.explanation}"
        for assessment in assessments
    )
    return ClaimVerification(
        claim_text=claim.text,
        claim_type=claim.claim_type,
        citation_ids=claim.citation_ids,
        classification=classification,
        explanation=explanations,
        source_assessments=assessments,
    )


def _claim_has_valid_support(
    claim: EvidenceClaim,
    allowed: dict[str, EvidenceCitation],
    paper_id: str | None = None,
) -> bool:
    if not claim.citation_ids or set(claim.supporting_quotes) != set(claim.citation_ids):
        return False
    for citation_id in claim.citation_ids:
        citation = allowed.get(citation_id)
        if citation is None or (paper_id is not None and citation.paper_id != paper_id):
            return False
        normalize = lambda value: " ".join(value.casefold().split())
        quote = normalize(claim.supporting_quotes[citation_id])
        excerpt = normalize(citation.exact_text)
        if not quote or quote not in excerpt:
            return False
    return True


def _search_abstracts(question: str, papers: Sequence[Paper], limit: int) -> list[EvidenceCitation]:
    terms = {token.casefold() for token in WORD_PATTERN.findall(question) if token.casefold() not in STOP_WORDS and len(token) > 2}
    if not terms:
        return []
    ranked: list[tuple[float, Paper, str]] = []
    for paper in papers:
        if not paper.abstract or (paper.provider == "upload" and paper.processing_status == "processed"):
            continue
        words = {token.casefold() for token in WORD_PATTERN.findall(paper.abstract) if token.casefold() not in STOP_WORDS}
        overlap = terms & words
        minimum = min(2, max(1, math.ceil(len(terms) / 4)))
        if len(overlap) >= minimum:
            ranked.append((len(overlap) / math.sqrt(max(len(words), 1)), paper, paper.abstract))
    ranked.sort(key=lambda row: row[0], reverse=True)
    result: list[EvidenceCitation] = []
    for _, paper, abstract in ranked[:limit]:
        citation_id = f"abstract:{paper.paper_id}"
        result.append(EvidenceCitation(
            citation_id=citation_id, passage_id=citation_id, paper_id=paper.paper_id,
            paper_title=paper.title, authors=paper.authors, publication_year=paper.publication_year,
            page_number=None, source_type="abstract", exact_text=abstract,
            source_url=str(paper.source_url) if paper.source_url else (str(paper.pdf_url) if paper.pdf_url else None),
        ))
    return result
