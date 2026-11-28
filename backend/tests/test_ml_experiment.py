import json
from pathlib import Path

import httpx
import pytest

from app.evaluation import EvidenceCheckInput, OpenAIClaimEvidenceEvaluator, RawEvidenceCheck
from app.ml.dataset import (
    CLASS_LABELS,
    ClaimEvidenceExample,
    DatasetError,
    assert_no_leakage,
    class_counts,
    load_scifact_examples,
    split_by_claim_and_paper,
    validate_manual_examples,
)
from app.ml.dashboard import get_ml_experiment_dashboard
from app.ml.experiment import calculate_metrics, train_experiment
from app.ml.runtime import (
    FallbackClaimEvidenceEvaluator,
    SciFactClaimEvidenceEvaluator,
    SciFactModelUnavailable,
    create_configured_claim_evaluator,
)


def _write_release(folder: Path, count: int = 48) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    corpus = []
    train = []
    dev = []
    for index in range(count):
        doc_id = 1000 + index
        corpus.append({"doc_id": doc_id, "title": f"Study {index}", "abstract": [f"Evidence statement number {index} supports or refutes outcome {index % 3}."]})
        claim = {
            "id": index,
            "claim": f"Outcome {index % 3} changes in condition {index}.",
            "cited_doc_ids": [doc_id],
            "evidence": ({str(doc_id): [{"label": "SUPPORT" if index % 3 == 0 else "CONTRADICT", "sentences": [0]}]}
                         if index % 3 != 2 else {}),
        }
        (train if index < count * 2 // 3 else dev).append(claim)
    for name, records in (("corpus.jsonl", corpus), ("claims_train.jsonl", train), ("claims_dev.jsonl", dev)):
        (folder / name).write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps({"dataset": "SciFact test fixture", "archive_sha256": "fixture"}), encoding="utf-8")


def test_dataset_loader_maps_support_refute_and_unannotated_cited_abstract(tmp_path: Path) -> None:
    _write_release(tmp_path, 18)
    examples = load_scifact_examples(tmp_path)
    assert {item.label for item in examples} == set(CLASS_LABELS)
    counts = class_counts(examples)
    assert counts["Supported"] > 0
    assert counts["Contradicted"] > 0
    assert counts["Insufficient evidence"] > 0
    assert all(item.claim and item.evidence and item.origin_split in {"train", "dev"} for item in examples)


def test_grouped_split_keeps_claims_and_papers_disjoint(tmp_path: Path) -> None:
    _write_release(tmp_path, 60)
    splits = split_by_claim_and_paper(load_scifact_examples(tmp_path), seed=17)
    assert set(splits) == {"train", "validation", "test"}
    assert all(splits[name] for name in splits)
    assert_no_leakage(splits)
    assert {item.example_id for item in splits["train"]}.isdisjoint({item.example_id for item in splits["test"]})


def test_leakage_check_rejects_related_claims_crossing_splits() -> None:
    base = dict(claim="claim", evidence="evidence", label="Supported", origin_split="train")
    splits = {
        "train": [ClaimEvidenceExample(example_id="a", claim_id="c1", document_id="d1", group_id="g1", **base)],
        "test": [ClaimEvidenceExample(example_id="b", claim_id="c2", document_id="d1", group_id="g2", **base)],
    }
    with pytest.raises(DatasetError, match="document_id values cross"):
        assert_no_leakage(splits)


def test_invalid_or_tiny_splits_fail_with_clear_message() -> None:
    with pytest.raises(DatasetError, match="At least six pairs"):
        split_by_claim_and_paper([])


def test_manual_data_loader_rejects_bad_labels_and_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "manual.jsonl"
    row = {"example_id": "same", "claim_id": "c", "document_id": "d", "claim": "claim", "evidence": "text",
           "label": "Invented", "group_id": "d", "origin_split": "manual"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="Invalid manual label"):
        validate_manual_examples(path)
    row["label"] = "Supported"
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="duplicate example IDs"):
        validate_manual_examples(path)


class _Predictor:
    def __init__(self, predictions):
        self.predictions = predictions
        self.received = None

    def predict(self, values):
        self.received = list(values)
        return self.predictions[:len(values)]


def _input(claim="The treatment lowered risk.", evidence="The treatment lowered risk in a small trial."):
    return EvidenceCheckInput(
        claim=claim, claim_type="finding", source_passage_id="paper:page:chunk", passage_text=evidence,
        paper_id="paper:one", paper_title="A paper", authors=[], publication_year=2024,
        page_number=3, section_heading="Results", source_type="pdf_passage",
    )


@pytest.mark.parametrize("prediction", list(CLASS_LABELS))
def test_classifier_inference_maps_three_scifact_labels(prediction: str) -> None:
    model = _Predictor([prediction])
    result = SciFactClaimEvidenceEvaluator(model).evaluate([_input()])
    assert result[0].classification == prediction
    assert "not confidence-calibrated" in result[0].explanation
    assert "claim: The treatment" in model.received[0]
    assert "evidence: The treatment" in model.received[0]


def test_missing_or_invalid_model_artifacts_are_reported(tmp_path: Path) -> None:
    with pytest.raises(SciFactModelUnavailable, match="not found"):
        SciFactClaimEvidenceEvaluator.from_file(tmp_path / "missing.joblib")
    bad = tmp_path / "bad.joblib"
    bad.write_text("not a model", encoding="utf-8")
    with pytest.raises(SciFactModelUnavailable, match="Could not load"):
        SciFactClaimEvidenceEvaluator.from_file(bad)


def test_invalid_inference_input_fails_closed() -> None:
    with pytest.raises(Exception, match="non-empty claim"):
        SciFactClaimEvidenceEvaluator(_Predictor(["Supported"])).evaluate([_input(evidence=" ")])


def test_metrics_include_per_class_and_confusion_matrix() -> None:
    expected = ["Supported", "Contradicted", "Insufficient evidence", "Supported"]
    predicted = ["Supported", "Supported", "Insufficient evidence", "Contradicted"]
    metrics = calculate_metrics(expected, predicted)
    assert metrics["accuracy"] == 0.5
    assert "macro_f1" in metrics
    assert set(metrics["per_class"]) == set(CLASS_LABELS)
    assert metrics["confusion_matrix"]["rows_true_columns_predicted"] == [[1, 1, 0], [1, 0, 0], [0, 0, 1]]


def test_training_runs_real_ml_and_compares_two_models_on_same_test_pairs(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _write_release(data, 72)
    config = {
        "experiment_name": "test-run", "random_seed": 8, "test_fraction": 0.2, "validation_fraction": 0.2,
        "model": {"ngram_range": [1, 2], "max_features": 2000, "min_df": 1,
                  "sublinear_tf": True, "C": 1.0, "max_iter": 200, "class_weight": "balanced"},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    observed = []

    def fake_llm(test_rows):
        observed.extend(test_rows)
        return [item.label for item in test_rows]

    result = train_experiment(data, config_path, tmp_path / "results.json", tmp_path / "model.joblib", llm_evaluator=fake_llm)
    assert result["training_ran"] is True
    assert result["experiment_status"] == "completed"
    assert result["pair_counts"]["train"] > 0
    assert result["pair_counts"]["validation"] > 0
    assert result["pair_counts"]["test"] == len(observed)
    assert result["llm_baseline"]["status"] == "completed"
    assert result["simple_baseline"]["held_out_test_metrics"]["confusion_matrix"]
    assert result["trained_model"]["held_out_test_metrics"]["macro_f1"] >= 0
    assert result["leakage_check"]["claim_ids_disjoint"] is True
    assert (tmp_path / "model.joblib").is_file()
    assert (tmp_path / "results.json").is_file()


def test_llm_comparison_is_not_run_without_a_key(monkeypatch) -> None:
    from app.ml.experiment import compare_with_existing_llm

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not configured"):
        compare_with_existing_llm([])


def test_fallback_uses_existing_llm_when_ml_model_fails() -> None:
    class Broken:
        def evaluate(self, inputs):
            raise RuntimeError("corrupt model")

    class LLM:
        def evaluate(self, inputs):
            return [RawEvidenceCheck(classification="Supported", explanation="mock fallback") for _ in inputs]

    evaluator = FallbackClaimEvidenceEvaluator(Broken(), LLM())
    result = evaluator.evaluate([_input()])
    assert result[0].classification == "Supported"
    assert evaluator.active_name == "openai_llm_fallback"


def test_evaluator_configuration_falls_back_when_model_is_missing(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CLAIM_EVALUATOR", "auto")
    monkeypatch.setenv("SCIFACT_MODEL_PATH", str(tmp_path / "missing.joblib"))
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-key")
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
        evaluator = create_configured_claim_evaluator(client)
    assert isinstance(evaluator, OpenAIClaimEvidenceEvaluator)


def test_dashboard_distinguishes_unrun_and_completed_results(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    results = tmp_path / "results.json"
    config.write_text("{}", encoding="utf-8")
    dashboard = get_ml_experiment_dashboard(results, config, tmp_path / "model.joblib")
    assert dashboard.experiment_status == "planned"
    assert dashboard.training_ran is False
    results.write_text(json.dumps({"experiment_status": "completed", "training_ran": True,
                                   "pair_counts": {"train": 10}, "trained_model": {"held_out_test_metrics": {"accuracy": 0.5}}}), encoding="utf-8")
    dashboard = get_ml_experiment_dashboard(results, config, tmp_path / "model.joblib")
    assert dashboard.experiment_status == "completed"
    assert dashboard.training_ran is True
    assert dashboard.runtime_model_available is False
    assert dashboard.warnings
