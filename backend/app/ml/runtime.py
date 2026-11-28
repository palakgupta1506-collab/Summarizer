"""Sklearn inference adapter for the current claim-evidence evaluator contract."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Sequence
import os

import joblib

from app.evaluation import EvidenceCheckInput, EvaluationProviderError, RawEvidenceCheck
from app.ml.dataset import CLASS_LABELS
from app.ml.experiment import DEFAULT_MODEL_PATH, format_pair


class SciFactModelUnavailable(RuntimeError):
    """A trained local SciFact classifier artifact is unavailable or invalid."""


class SciFactClaimEvidenceEvaluator:
    def __init__(self, model) -> None:
        self.model = model

    @classmethod
    def from_file(cls, path: Path) -> "SciFactClaimEvidenceEvaluator":
        if not path.is_file():
            raise SciFactModelUnavailable(f"Trained SciFact classifier was not found at {path}.")
        try:
            model = joblib.load(path)
            if not callable(getattr(model, "predict", None)):
                raise TypeError("Saved artifact has no predict method.")
            return cls(model)
        except Exception as exc:
            raise SciFactModelUnavailable(f"Could not load the trained SciFact classifier: {exc}") from exc

    def evaluate(self, inputs: Sequence[EvidenceCheckInput]) -> list[RawEvidenceCheck]:
        if not inputs:
            return []
        if any(not item.claim.strip() or not item.passage_text.strip() for item in inputs):
            raise EvaluationProviderError("ML verification requires non-empty claim and evidence text.")
        try:
            predictions = self.model.predict([format_pair(item.claim, item.passage_text) for item in inputs])
            results = []
            for prediction in predictions:
                label = str(prediction)
                if label not in CLASS_LABELS:
                    raise ValueError(f"Model returned an unknown SciFact label: {label}")
                mapped = {
                    "Supported": "Supported",
                    "Contradicted": "Contradicted",
                    "Insufficient evidence": "Insufficient evidence",
                }[label]
                results.append(RawEvidenceCheck(
                    classification=mapped,
                    explanation=f"SciFact TF-IDF/logistic-regression model predicted {label}. This prediction is not confidence-calibrated.",
                ))
            return results
        except (ValueError, TypeError, AttributeError) as exc:
            raise EvaluationProviderError(f"SciFact classifier inference failed: {exc}") from exc


class FallbackClaimEvidenceEvaluator:
    """Prefer a trained classifier and fall back to the existing LLM on model failure."""

    def __init__(self, primary, fallback) -> None:
        self.primary = primary
        self.fallback = fallback
        self.active_name = "trained_scifact_classifier"

    def evaluate(self, inputs: Sequence[EvidenceCheckInput]) -> list[RawEvidenceCheck]:
        try:
            return self.primary.evaluate(inputs)
        except Exception:
            if self.fallback is None:
                raise
            self.active_name = "openai_llm_fallback"
            return self.fallback.evaluate(inputs)


def create_configured_claim_evaluator(client, *, api_key: str | None = None):
    """Select ML/LLM using CLAIM_EVALUATOR; auto prefers a usable local ML artifact."""
    from app.evaluation import OpenAIClaimEvidenceEvaluator

    mode = os.getenv("CLAIM_EVALUATOR", "auto").strip().lower()
    if mode not in {"auto", "ml", "llm"}:
        mode = "auto"
    llm = OpenAIClaimEvidenceEvaluator(client, api_key=api_key) if (api_key or os.getenv("OPENAI_API_KEY")) else None
    if mode == "llm":
        return llm
    model_path = Path(os.getenv("SCIFACT_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    try:
        machine = SciFactClaimEvidenceEvaluator.from_file(model_path)
    except SciFactModelUnavailable:
        return llm
    return FallbackClaimEvidenceEvaluator(machine, llm)
