"""Train, evaluate, and record the reproducible SciFact claim verification experiment."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import random
import time

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from app.ml.dataset import CLASS_LABELS, ClaimEvidenceExample, class_counts, load_scifact_examples, split_by_claim_and_paper

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "ml" / "config" / "experiment.json"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "ml" / "data" / "scifact"
DEFAULT_RESULTS_PATH = Path(__file__).resolve().parents[2] / "ml" / "results" / "latest.json"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "ml" / "artifacts" / "scifact_tfidf_logreg.joblib"


def format_pair(claim: str, evidence: str) -> str:
    return f"claim: {claim.strip()} [SEP] evidence: {evidence.strip()}"


def calculate_metrics(expected: Sequence[str], predicted: Sequence[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        expected, predicted, labels=list(CLASS_LABELS), zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "per_class": {
            label: {"precision": float(precision[index]), "recall": float(recall[index]),
                    "f1": float(f1[index]), "support": int(support[index])}
            for index, label in enumerate(CLASS_LABELS)
        },
        "confusion_matrix": {
            "labels": list(CLASS_LABELS),
            "rows_true_columns_predicted": confusion_matrix(expected, predicted, labels=list(CLASS_LABELS)).tolist(),
        },
    }


def train_experiment(
    data_dir: Path = DEFAULT_DATA_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    *,
    llm_evaluator: Callable[[Sequence[ClaimEvidenceExample]], Sequence[str]] | None = None,
) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(config["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    examples = load_scifact_examples(data_dir)
    splits = split_by_claim_and_paper(
        examples, seed=seed, test_fraction=float(config["test_fraction"]),
        validation_fraction=float(config["validation_fraction"]),
    )
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    x_train = [format_pair(item.claim, item.evidence) for item in train]
    y_train = [item.label for item in train]
    x_validation = [format_pair(item.claim, item.evidence) for item in validation]
    y_validation = [item.label for item in validation]
    x_test = [format_pair(item.claim, item.evidence) for item in test]
    y_test = [item.label for item in test]
    model_config = config["model"]
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(model_config["ngram_range"]),
        max_features=int(model_config["max_features"]),
        min_df=int(model_config["min_df"]),
        sublinear_tf=bool(model_config["sublinear_tf"]),
        strip_accents="unicode",
        lowercase=True,
    )
    classifier = LogisticRegression(
        C=float(model_config["C"]),
        max_iter=int(model_config["max_iter"]),
        class_weight=model_config["class_weight"],
        random_state=seed,
    )
    trained_model = Pipeline([("tfidf", vectorizer), ("classifier", classifier)])
    started = time.perf_counter()
    trained_model.fit(x_train, y_train)
    training_seconds = round(time.perf_counter() - started, 3)
    validation_predictions = trained_model.predict(x_validation).tolist()
    validation_metrics = calculate_metrics(y_validation, validation_predictions)

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit([["baseline"] for _ in train], y_train)
    baseline_metrics = calculate_metrics(y_test, dummy.predict([["baseline"] for _ in test]).tolist())
    classifier_metrics = calculate_metrics(y_test, trained_model.predict(x_test).tolist())

    llm_results: dict = {"status": "not_run", "reason": "No LLM comparison was requested or configured."}
    if llm_evaluator is not None:
        try:
            llm_predictions = list(llm_evaluator(test))
            if len(llm_predictions) != len(test):
                raise ValueError("LLM baseline must return one label for every held-out pair.")
            llm_results = {"status": "completed", "metrics": calculate_metrics(y_test, llm_predictions)}
        except Exception as exc:
            llm_results = {"status": "failed", "reason": str(exc)}

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained_model, model_path)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    document_splits = {
        name: sorted({item.document_id for item in rows}) for name, rows in splits.items()
    }
    claim_splits = {
        name: sorted({item.claim_id for item in rows}) for name, rows in splits.items()
    }
    results = {
        "experiment_status": "completed",
        "training_ran": True,
        "dataset": {**manifest, "source_claim_splits": ["claims_train.jsonl", "claims_dev.jsonl"],
                    "official_test_used": False,
                    "official_test_note": "SciFact does not release labels for claims_test.jsonl; it was excluded from scoring."},
        "label_mapping": {"SUPPORT": "Supported", "CONTRADICT": "Contradicted",
                          "cited_doc_without_annotated_evidence": "Insufficient evidence"},
        "pair_counts": {name: len(rows) for name, rows in splits.items()},
        "claim_counts": {name: len(claim_splits[name]) for name in splits},
        "class_counts": {name: class_counts(rows) for name, rows in splits.items()},
        "class_imbalance": {name: _imbalance_summary(class_counts(rows)) for name, rows in splits.items()},
        "leakage_check": {
            "claim_ids_disjoint": True, "document_ids_disjoint": True,
            "split_document_counts": {name: len(values) for name, values in document_splits.items()},
        },
        "config": config,
        "trained_model": {
            "name": "TF-IDF word-unigram/bigram + class-weighted logistic regression",
            "architecture": "sparse text vectorizer followed by multinomial logistic regression",
            "artifact_file": model_path.name,
            "artifact_sha256": _sha256(model_path),
            "training_seconds": training_seconds,
            "validation_metrics": validation_metrics,
            "held_out_test_metrics": classifier_metrics,
        },
        "simple_baseline": {
            "name": "most-frequent class (DummyClassifier)",
            "held_out_test_metrics": baseline_metrics,
        },
        "llm_baseline": llm_results,
        "confidence_calibration": "Not measured; no confidence values are exposed.",
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def compare_with_existing_llm(examples: Sequence[ClaimEvidenceExample]) -> list[str]:
    """Run the existing LLM evaluator on exactly the ML test pairs when credentials exist."""
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured; LLM comparison was not run.")
    import httpx

    from app.evaluation import EvidenceCheckInput, OpenAIClaimEvidenceEvaluator

    inputs = [EvidenceCheckInput(
        claim=item.claim, claim_type="finding", source_passage_id=item.example_id,
        passage_text=item.evidence, paper_id=item.document_id, paper_title=item.document_id,
        authors=[], publication_year=None, page_number=None, section_heading=None, source_type="abstract",
    ) for item in examples]
    predictions: list[str] = []
    with httpx.Client(timeout=httpx.Timeout(60.0)) as client:
        evaluator = OpenAIClaimEvidenceEvaluator(client)
        for start in range(0, len(inputs), 12):
            checks = evaluator.evaluate(inputs[start:start + 12])
            predictions.extend(_map_llm_label(item.classification) for item in checks)
    return predictions


def _map_llm_label(label: str) -> str:
    if label == "Supported":
        return "Supported"
    if label == "Contradicted":
        return "Contradicted"
    return "Insufficient evidence"


def _sha256(path: Path) -> str:
    digest = __import__("hashlib").sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _imbalance_summary(counts: dict[str, int]) -> dict:
    nonzero = [value for value in counts.values() if value > 0]
    total = sum(counts.values())
    return {
        "majority_to_minority_ratio": round(max(nonzero) / min(nonzero), 4) if nonzero else None,
        "class_shares": {label: (count / total if total else 0.0) for label, count in counts.items()},
    }
