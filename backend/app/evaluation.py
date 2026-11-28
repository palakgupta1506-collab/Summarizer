"""Modular baseline for checking claim-to-passage support with an LLM evaluator."""

from collections.abc import Sequence
from typing import Literal, Protocol
import json
import os

import httpx
from pydantic import BaseModel, Field

RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_CHAT_MODEL = "gpt-6.2-astra"


class EvidenceCheckInput(BaseModel):
    claim: str
    claim_type: Literal["finding", "interpretation", "speculation"]
    source_passage_id: str
    passage_text: str
    paper_id: str
    paper_title: str
    authors: list[str]
    publication_year: int | None
    page_number: int | None
    section_heading: str | None
    source_type: Literal["pdf_passage", "abstract"]


class RawEvidenceCheck(BaseModel):
    classification: Literal["Supported", "Partially supported", "Unsupported", "Contradicted", "Insufficient evidence"]
    explanation: str = Field(min_length=1)


class IndexedEvidenceCheck(RawEvidenceCheck):
    item_index: int = Field(ge=0)


class EvaluationBatch(BaseModel):
    evaluations: list[IndexedEvidenceCheck]


class EvaluationProviderError(RuntimeError):
    """Evidence evaluation is unavailable or returned an unusable response."""


class ClaimEvidenceEvaluator(Protocol):
    def evaluate(self, inputs: Sequence[EvidenceCheckInput]) -> list[RawEvidenceCheck]: ...


class OpenAIClaimEvidenceEvaluator:
    """LLM-based baseline; no NLI model has been trained or calibrated here."""

    def __init__(self, client: httpx.Client, api_key: str | None = None, model: str | None = None) -> None:
        self.client = client
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.model = model or os.getenv("OPENAI_VERIFICATION_MODEL") or os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)

    def evaluate(self, inputs: Sequence[EvidenceCheckInput]) -> list[RawEvidenceCheck]:
        if not inputs:
            return []
        if not self.api_key:
            raise EvaluationProviderError("OPENAI_API_KEY is not configured for claim verification.")
        tasks = [
            {"item_index": index, **item.model_dump()}
            for index, item in enumerate(inputs)
        ]
        instructions = (
            "You are a conservative claim-evidence evaluator. Evaluate each research claim against ONLY its paired "
            "source passage; do not use outside knowledge or other tasks. Label Supported only when the passage "
            "directly entails all important parts of the claim. Label Partially supported when it entails some but "
            "not all important parts, or only a narrower version. Label Contradicted when the passage states a result "
            "incompatible with the claim. Otherwise label Unsupported. Absence of evidence is Unsupported, not "
            "Contradicted. A claim that overgeneralizes a study's narrow population, model, dataset, or test result "
            "is Partially supported unless the passage explicitly negates it. Explain the exact relation briefly, "
            "including what is missing or inconsistent. Return JSON with an evaluations array; each entry contains "
            "item_index, classification, and explanation. Do not return confidence scores."
        )
        try:
            response = self.client.post(
                RESPONSES_URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "instructions": instructions,
                    "input": json.dumps({"claim_evidence_pairs": tasks}, ensure_ascii=False),
                    "text": {"format": {"type": "json_object"}},
                },
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") != "completed":
                raise EvaluationProviderError("The claim verifier did not complete its response.")
            text = next((
                item.get("text")
                for output_item in payload.get("output", []) if output_item.get("type") == "message"
                for item in output_item.get("content", []) if item.get("type") == "output_text"
            ), None)
            if not text:
                raise EvaluationProviderError("The claim verifier returned no structured output.")
            batch = EvaluationBatch.model_validate_json(text)
            by_index = {item.item_index: item for item in batch.evaluations}
            expected = set(range(len(inputs)))
            if set(by_index) != expected or len(batch.evaluations) != len(inputs):
                raise EvaluationProviderError("The verifier returned missing or duplicate claim-source assessments.")
            return [RawEvidenceCheck(
                classification=by_index[index].classification,
                explanation=by_index[index].explanation,
            ) for index in range(len(inputs))]
        except EvaluationProviderError:
            raise
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise EvaluationProviderError(f"Claim verification failed: {exc}") from exc
