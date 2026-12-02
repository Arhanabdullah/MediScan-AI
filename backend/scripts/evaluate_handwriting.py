"""Evaluate a trained handwriting classifier on a held-out split.

Usage (from backend/):
    python scripts/evaluate_handwriting.py
    python scripts/evaluate_handwriting.py --split test --output reports/handwriting.json
    python scripts/evaluate_handwriting.py --data "C:\\path\\to\\samples.json" --artifact "C:\\path\\to\\model.joblib"
    python scripts/evaluate_handwriting.py --artifact "data/models/handwriting_cnn.pt"

Both ``.joblib`` HOG pipelines and ``.pt`` transfer-learning checkpoints are
supported. Reports use a synthetic-only note by default; pass --note for custom
datasets.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import BACKEND_DIR, settings
from app.services.ml.handwriting_classifier import (
    HandwritingMedicineClassifier,
    load_handwriting_artifact,
    resolve_classifier_settings,
)

CONFIG = settings.handwriting
DEFAULT_NOTE = "Synthetic handwriting evaluation only. Not a real-handwriting or clinical accuracy claim."


def _resolve_path(value: str | Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else BACKEND_DIR / path


def _default_metadata(artifact_path: Path) -> Path:
    classifier_settings = resolve_classifier_settings()
    configured_artifact = _resolve_path(classifier_settings["artifact"])
    if artifact_path.resolve() == configured_artifact.resolve():
        return _resolve_path(classifier_settings["metadata"])
    # Ad-hoc artifacts use the sibling metrics card written by the training scripts.
    return artifact_path.with_suffix(".json")


def _classification_metrics(expected: Counter, predicted: Counter) -> dict[str, float]:
    true_positive = sum((expected & predicted).values())
    false_positive = sum(predicted.values()) - true_positive
    false_negative = sum(expected.values()) - true_positive
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate(
    data_path: Path,
    artifact_path: Path,
    split: str,
    min_score: float | None = None,
    note: str = DEFAULT_NOTE,
    metadata_path: Path | None = None,
) -> dict[str, Any]:
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    samples = [
        item for item in payload["samples"] if item.get("split") == split
    ]
    if not samples:
        raise ValueError(f"No samples in split '{split}' of {data_path}")

    classifier_settings = resolve_classifier_settings()
    pipeline = load_handwriting_artifact(
        artifact_path, classifier_settings.get("torch") or {}
    )
    if pipeline is None:
        raise ValueError(
            f"Unable to load handwriting artifact: {artifact_path}. "
            "Install the matching optional dependencies and check the file."
        )

    metadata_path = metadata_path or _default_metadata(artifact_path)
    metadata: dict[str, Any] = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    runtime_config = dict(CONFIG)
    if min_score is not None:
        runtime_config["min_score"] = float(min_score)
    classifier = HandwritingMedicineClassifier(pipeline, metadata, runtime_config)

    expected: Counter = Counter()
    predicted: Counter = Counter()
    low_confidence = 0
    correct = 0
    for sample in samples:
        image_path = data_path.parent / str(sample["image"])
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unable to read handwriting image: {image_path}")
        label = str(sample["label"])
        expected[label] += 1
        result = classifier.predict(image)
        if result is None:
            low_confidence += 1
            continue
        predicted[result[0]] += 1
        correct += int(result[0] == label)

    metrics = _classification_metrics(expected, predicted)
    return {
        "sample_count": len(samples),
        "split": split,
        "accuracy": round(correct / len(samples), 4),
        **metrics,
        "low_confidence_count": low_confidence,
        "note": note,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / str(CONFIG.get("manifest", "data/handwriting/samples.json")),
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / str(resolve_classifier_settings()["artifact"]),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Metrics card path (default: inferred from the artifact)",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--note", default=DEFAULT_NOTE, help="Provenance note written to the report.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    result = evaluate(
        args.data,
        args.artifact,
        args.split,
        args.min_score,
        args.note,
        args.metadata,
    )
    print(json.dumps(result, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
