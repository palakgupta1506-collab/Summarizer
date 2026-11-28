"""SciFact download, pair construction, and leakage-aware split utilities."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
import tarfile
from datetime import datetime, timezone
from urllib.request import urlopen

from pydantic import BaseModel, Field, ValidationError
from sklearn.model_selection import GroupShuffleSplit

DATASET_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
CLASS_LABELS = ("Supported", "Contradicted", "Insufficient evidence")
LABEL_MAP = {"SUPPORT": "Supported", "CONTRADICT": "Contradicted"}


class ClaimEvidenceExample(BaseModel):
    example_id: str
    claim_id: str
    document_id: str
    claim: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    label: str
    group_id: str
    origin_split: str


class DatasetError(ValueError):
    """SciFact release is missing required data or contains invalid examples."""


def download_scifact(data_dir: Path, *, timeout: float = 60.0) -> dict[str, str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "scifact-release.tar.gz"
    digest = hashlib.sha256()
    try:
        with urlopen(DATASET_URL, timeout=timeout) as response, archive.open("wb") as target:
            while block := response.read(1024 * 1024):
                digest.update(block)
                target.write(block)
        _safe_extract(archive, data_dir)
    except Exception as exc:
        archive.unlink(missing_ok=True)
        raise DatasetError(f"Could not download/prepare the official SciFact release: {exc}") from exc
    manifest = {
        "dataset": "SciFact",
        "source_url": DATASET_URL,
        "release_locator": "AllenAI official latest archive; content is pinned by the SHA-256 below",
        "archive_sha256": digest.hexdigest(),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "license_notice": {
            "claims_and_annotations": "CC BY 4.0",
            "corpus_abstracts": "ODC-By 1.0 (S2ORC)",
            "license_source": "https://github.com/allenai/scifact/blob/master/LICENSE.md",
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _safe_extract(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, "r:gz") as bundle:
        allowed = {"corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl", "claims_test.jsonl"}
        extracted: set[str] = set()
        for member in bundle.getmembers():
            name = Path(member.name).name
            if name in allowed and member.isfile():
                source = bundle.extractfile(member)
                if source is None:
                    continue
                (destination / name).write_bytes(source.read())
                extracted.add(name)
        if not extracted.issuperset({"corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl"}):
            raise DatasetError("SciFact archive does not contain corpus.jsonl, claims_train.jsonl, and claims_dev.jsonl.")


def load_scifact_examples(data_dir: Path) -> list[ClaimEvidenceExample]:
    corpus_path = data_dir / "corpus.jsonl"
    train_path = data_dir / "claims_train.jsonl"
    dev_path = data_dir / "claims_dev.jsonl"
    if not all(path.is_file() for path in (corpus_path, train_path, dev_path)):
        raise DatasetError("SciFact files are missing. Run the prepare command before training.")
    corpus = {str(row["doc_id"]): row for row in _read_jsonl(corpus_path)}
    examples: list[ClaimEvidenceExample] = []
    for split, path in (("train", train_path), ("dev", dev_path)):
        for claim_row in _read_jsonl(path):
            claim_id = str(claim_row["id"])
            claim = str(claim_row.get("claim", "")).strip()
            if not claim:
                continue
            gold = claim_row.get("evidence") or {}
            pair_labels: dict[str, str] = {}
            for document_id, rationales in gold.items():
                labels = {LABEL_MAP.get(str(item.get("label", "")).upper()) for item in rationales}
                labels.discard(None)
                if len(labels) == 1:
                    pair_labels[str(document_id)] = next(iter(labels))
                elif len(labels) > 1:
                    raise DatasetError(f"Claim {claim_id}, document {document_id} has conflicting SciFact rationale labels.")
            for document_id in claim_row.get("cited_doc_ids", []):
                doc_key = str(document_id)
                if doc_key not in corpus:
                    continue
                label = pair_labels.get(doc_key, "Insufficient evidence")
                abstract = " ".join(str(sentence).strip() for sentence in corpus[doc_key].get("abstract", []) if str(sentence).strip())
                if not abstract:
                    continue
                examples.append(ClaimEvidenceExample(
                    example_id=f"{claim_id}:{doc_key}", claim_id=claim_id, document_id=doc_key,
                    claim=claim, evidence=abstract, label=label,
                    group_id="", origin_split=split,
                ))
    if not examples:
        raise DatasetError("The labelled SciFact train/dev files produced no claim-document pairs.")
    return _assign_leakage_groups(examples)


def _assign_leakage_groups(examples: list[ClaimEvidenceExample]) -> list[ClaimEvidenceExample]:
    """Connected components keep both claim IDs and evidence paper IDs within one split."""
    parent: dict[str, str] = {}

    def root(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        a, b = root(left), root(right)
        if a != b:
            parent[b] = a

    for item in examples:
        union(f"claim:{item.claim_id}", f"paper:{item.document_id}")
    return [item.model_copy(update={"group_id": root(f"claim:{item.claim_id}")}) for item in examples]


def split_by_claim_and_paper(
    examples: list[ClaimEvidenceExample], *, seed: int = 42, test_fraction: float = 0.2,
    validation_fraction: float = 0.2,
) -> dict[str, list[ClaimEvidenceExample]]:
    """Two group-aware shuffles; no claim or cited abstract can cross a split."""
    if len(examples) < 6 or not 0 < test_fraction < 0.5 or not 0 < validation_fraction < 0.5:
        raise DatasetError("At least six pairs and valid split fractions are required.")
    groups = [item.group_id for item in examples]
    indices = list(range(len(examples)))
    try:
        train_validation_idx, test_idx = next(GroupShuffleSplit(
            n_splits=1, test_size=test_fraction, random_state=seed,
        ).split(indices, groups=groups))
    except ValueError as exc:
        raise DatasetError(f"Could not create a grouped test split: {exc}") from exc
    train_validation = [examples[index] for index in train_validation_idx]
    relative_validation = validation_fraction / (1.0 - test_fraction)
    local_groups = [item.group_id for item in train_validation]
    try:
        train_idx, validation_idx = next(GroupShuffleSplit(
            n_splits=1, test_size=relative_validation, random_state=seed + 1,
        ).split(list(range(len(train_validation))), groups=local_groups))
    except ValueError as exc:
        raise DatasetError(f"Could not create grouped train/validation splits: {exc}") from exc
    result = {
        "train": [train_validation[index] for index in train_idx],
        "validation": [train_validation[index] for index in validation_idx],
        "test": [examples[index] for index in test_idx],
    }
    assert_no_leakage(result)
    return result


def assert_no_leakage(splits: dict[str, list[ClaimEvidenceExample]]) -> None:
    names = list(splits)
    for index, left_name in enumerate(names):
        left = splits[left_name]
        for right_name in names[index + 1:]:
            right = splits[right_name]
            for attribute in ("claim_id", "document_id"):
                overlap = {getattr(item, attribute) for item in left} & {getattr(item, attribute) for item in right}
                if overlap:
                    raise DatasetError(f"Leakage: {attribute} values cross {left_name}/{right_name}: {sorted(overlap)[:3]}")


def class_counts(examples: Iterable[ClaimEvidenceExample]) -> dict[str, int]:
    counts = Counter(item.label for item in examples)
    return {label: counts.get(label, 0) for label in CLASS_LABELS}


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    try:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise DatasetError(f"Invalid JSON at {path.name}:{line_number}: {exc}") from exc
    except OSError as exc:
        raise DatasetError(f"Could not read {path}: {exc}") from exc
    return rows


def validate_manual_examples(path: Path) -> list[ClaimEvidenceExample]:
    examples = []
    for index, row in enumerate(_read_jsonl(path), 1):
        try:
            item = ClaimEvidenceExample.model_validate(row)
        except ValidationError as exc:
            raise DatasetError(f"Invalid manually labelled example at row {index}: {exc}") from exc
        if item.label not in CLASS_LABELS:
            raise DatasetError(f"Invalid manual label at row {index}: {item.label}")
        examples.append(item)
    if len({item.example_id for item in examples}) != len(examples):
        raise DatasetError("Manual annotation file contains duplicate example IDs.")
    return examples
