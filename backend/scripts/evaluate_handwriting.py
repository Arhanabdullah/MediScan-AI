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
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import BACKEND_DIR, settings
from app.services.handwriting import segment_words
from app.services.ml.handwriting_classifier import (
    HandwritingClassifier,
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


def _build_classifier(
    artifact_path: Path,
    min_score: float | None,
    metadata_path: Path | None,
) -> HandwritingClassifier:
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
    return HandwritingClassifier(pipeline, metadata, runtime_config)


def _normalise_medicine(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _expected_labels(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in re.split(r"[\n;,]+", text) if part.strip()]


def load_crop_labels(labels_path: Path) -> list[dict[str, Any]]:
    """Load per-prescription ground truth for segmented-crop evaluation.

    Accepted forms:
        {"samples": [{"image": "page.png", "labels": ["paracetamol"]}]}
        {"page.png": ["paracetamol"]}
        [{"image": "page.png", "medicines": "paracetamol; cetirizine"}]
    """
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        entries = payload["samples"]
    elif isinstance(payload, dict) and isinstance(
        payload.get("prescriptions"), list
    ):
        entries = payload["prescriptions"]
    elif isinstance(payload, dict):
        entries = [
            {"image": image, "labels": labels}
            for image, labels in payload.items()
            if image not in {"note", "disclaimer"}
        ]
    elif isinstance(payload, list):
        entries = payload
    else:
        raise ValueError(f"Unsupported crop labels format in {labels_path}")

    samples: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        image = (
            entry.get("image")
            or entry.get("file")
            or entry.get("filename")
            or entry.get("name")
        )
        if not image:
            continue
        expected = (
            entry.get("labels")
            or entry.get("medicines")
            or entry.get("expected")
            or entry.get("ground_truth")
            or entry.get("text")
        )
        samples.append(
            {
                "image": str(image),
                "labels": _expected_labels(expected),
            }
        )
    if not samples:
        raise ValueError(f"No usable prescription labels found in {labels_path}")
    return samples


def _matches_expected(prediction: str, expected: list[str]) -> bool:
    predicted = _normalise_medicine(prediction)
    if not predicted:
        return False
    for label in expected:
        normalised = _normalise_medicine(label)
        if not normalised:
            continue
        if predicted == normalised:
            return True
        if predicted in normalised or normalised in predicted:
            return True
        if difflib.SequenceMatcher(None, predicted, normalised).ratio() >= 0.80:
            return True
    return False


def evaluate_crops(
    prescriptions_dir: Path,
    labels_path: Path,
    artifact_path: Path,
    min_score: float | None = None,
    note: str = (
        "Crop evaluation on real prescription layouts with segment_words(). "
        "Not a clinical accuracy claim."
    ),
    metadata_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate ``segment_words()`` + classifier on labelled prescription pages.

    Precision is correct accepted crops divided by all accepted crops. The
    false-positive rate is wrongly accepted crops divided by every crop the
    segmenter produced, including crops the classifier correctly rejected.
    """
    samples = load_crop_labels(labels_path)
    classifier = _build_classifier(artifact_path, min_score, metadata_path)

    total_crops = 0
    accepted_crops = 0
    correct_crops = 0
    false_positive_crops = 0
    expected_count = 0
    per_image: list[dict[str, Any]] = []

    for sample in samples:
        image_path = prescriptions_dir / str(sample["image"])
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unable to read prescription image: {image_path}")
        expected = list(sample["labels"])
        expected_count += len(expected)
        crops = segment_words(image, CONFIG.get("segmentation"))
        page_accepted = 0
        page_correct = 0
        page_false_positive = 0
        for crop in crops:
            total_crops += 1
            result = classifier.predict(crop.image)
            if result is None:
                continue
            accepted_crops += 1
            page_accepted += 1
            if _matches_expected(result[0], expected):
                correct_crops += 1
                page_correct += 1
            else:
                false_positive_crops += 1
                page_false_positive += 1
        per_image.append(
            {
                "image": sample["image"],
                "crop_count": len(crops),
                "expected": expected,
                "accepted_crops": page_accepted,
                "correct_crops": page_correct,
                "false_positive_crops": page_false_positive,
            }
        )

    precision = (
        correct_crops / accepted_crops if accepted_crops else 0.0
    )
    false_positive_rate = (
        false_positive_crops / total_crops if total_crops else 0.0
    )
    accuracy = correct_crops / total_crops if total_crops else 0.0
    recall = correct_crops / expected_count if expected_count else 0.0

    return {
        "mode": "segmented_prescription_crops",
        "sample_count": len(samples),
        "crop_count": total_crops,
        "accepted_crop_count": accepted_crops,
        "correct_crop_count": correct_crops,
        "false_positive_crop_count": false_positive_crops,
        "expected_medicine_count": expected_count,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "samples": per_image,
        "note": note,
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

    classifier = _build_classifier(artifact_path, min_score, metadata_path)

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
    parser.add_argument(
        "--prescriptions",
        "--crops-dir",
        dest="prescriptions",
        type=Path,
        default=None,
        help=(
            "Folder of real prescription images. Runs segment_words() and "
            "evaluates the resulting crops against --labels."
        ),
    )
    parser.add_argument(
        "--labels",
        "--labels-json",
        dest="labels",
        type=Path,
        default=None,
        help=(
            "Ground-truth labels for --prescriptions (default: labels.json "
            "inside that folder)"
        ),
    )
    parser.add_argument("--note", default=DEFAULT_NOTE, help="Provenance note written to the report.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    if args.prescriptions is not None:
        labels_path = args.labels or (args.prescriptions / "labels.json")
        result = evaluate_crops(
            args.prescriptions,
            labels_path,
            args.artifact,
            args.min_score,
            note=(
                "Crop evaluation on segmented real prescription layouts. "
                "Not a clinical accuracy claim."
            ),
            metadata_path=args.metadata,
        )
    else:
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
