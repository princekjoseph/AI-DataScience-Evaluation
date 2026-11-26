"""Train, evaluate, and persist the bank marketing prediction model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from agent_submission.modeling import (
    evaluate_model,
    load_dataset,
    prepare_features_and_target,
    train_model,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    data = load_dataset(args.data)
    features, target = prepare_features_and_target(data)
    model, _, X_test, _, y_test = train_model(features, target)
    metrics = evaluate_model(model, X_test, y_test)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "bank_marketing_random_forest.joblib"
    metrics_path = args.output_dir / "evaluation_metrics.json"
    joblib.dump(model, model_path, compress=3)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
