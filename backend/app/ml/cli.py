"""Command-line interface for repeatable SciFact preparation and evaluation."""

import argparse
import json
from pathlib import Path

from app.ml.dataset import DatasetError, download_scifact
from app.ml.experiment import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_RESULTS_PATH,
    compare_with_existing_llm,
    train_experiment,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare or train/evaluate the SciFact claim-evidence classifier.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Download the official SciFact release and create a hash manifest.")
    prepare.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    train = commands.add_parser("train", help="Group-split, train, evaluate, and save structured experiment results.")
    train.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    train.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    train.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    train.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    train.add_argument("--compare-llm", action="store_true", help="Compare with the configured live LLM evaluator on the same test pairs; requires OPENAI_API_KEY and may incur API cost.")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            result = download_scifact(args.data_dir)
        else:
            llm = compare_with_existing_llm if args.compare_llm else None
            result = train_experiment(
                args.data_dir, args.config, args.results, args.model, llm_evaluator=llm,
            )
        print(json.dumps(result, indent=2))
    except (DatasetError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Experiment failed: {exc}\n")


if __name__ == "__main__":
    main()

