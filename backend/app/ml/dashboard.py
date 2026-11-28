"""Read-only experiment registry exposed to the frontend dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

from app.ml.experiment import DEFAULT_CONFIG_PATH, DEFAULT_MODEL_PATH, DEFAULT_RESULTS_PATH


class MLExperimentDashboard(BaseModel):
    experiment_status: str = "planned"
    training_ran: bool = False
    training_progress: float | None = None
    dataset: dict = Field(default_factory=dict)
    pair_counts: dict[str, int] = Field(default_factory=dict)
    claim_counts: dict[str, int] = Field(default_factory=dict)
    class_counts: dict[str, dict[str, int]] = Field(default_factory=dict)
    class_imbalance: dict[str, dict] = Field(default_factory=dict)
    leakage_check: dict = Field(default_factory=dict)
    config: dict = Field(default_factory=dict)
    trained_model: dict = Field(default_factory=dict)
    simple_baseline: dict = Field(default_factory=dict)
    llm_baseline: dict = Field(default_factory=lambda: {"status": "not_run"})
    runtime_model_available: bool = False
    evaluator_mode: str = "auto"
    warnings: list[str] = Field(default_factory=list)


def get_ml_experiment_dashboard(
    results_path: Path = DEFAULT_RESULTS_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    model_path: Path | None = None,
) -> MLExperimentDashboard:
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    result = json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else {}
    configured_path = model_path or Path(os.getenv("SCIFACT_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    warnings: list[str] = []
    if result.get("experiment_status") != "completed":
        warnings.append("No completed training result is recorded. A dashboard status is not evidence that training ran.")
    elif not configured_path.is_file():
        warnings.append("The experiment is completed, but its local model artifact is not installed; the runtime uses the configured fallback.")
    return MLExperimentDashboard(
        experiment_status=result.get("experiment_status", "planned"),
        training_ran=bool(result.get("training_ran", False)),
        training_progress=None,
        dataset=result.get("dataset", {}), pair_counts=result.get("pair_counts", {}),
        claim_counts=result.get("claim_counts", {}), class_counts=result.get("class_counts", {}),
        class_imbalance=result.get("class_imbalance", {}),
        leakage_check=result.get("leakage_check", {}), config=result.get("config", config),
        trained_model=result.get("trained_model", {}), simple_baseline=result.get("simple_baseline", {}),
        llm_baseline=result.get("llm_baseline", {"status": "not_run"}),
        runtime_model_available=configured_path.is_file(),
        evaluator_mode=os.getenv("CLAIM_EVALUATOR", "auto"), warnings=warnings,
    )
