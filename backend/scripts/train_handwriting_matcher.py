"""Train and evaluate a handwriting medicine word classifier.

Produces a versioned joblib artifact plus a JSON metrics card. The held-out
test split is never used for fitting. The default data is synthetic, but
``--data`` and ``--note`` support real labelled word images kept outside git.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings

try:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    from sklearn.pipeline import Pipeline
except ImportError as error:  # pragma: no cover - depends on optional packages
    raise SystemExit(
        "Training requires scikit-learn and joblib: pip install -r requirements.txt"
    ) from error

from app.services.ml.handwriting_features import HOGFeatureExtractor

CONFIG = settings.handwriting
MODEL_CONFIG = CONFIG["model"]
DEFAULT_NOTE = "Trained only on synthetic font-rendered handwriting. Not real handwriting or a clinical claim."


def _load(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples") if isinstance(payload, dict) else payload
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"No samples found in {path}")
    return (payload if isinstance(payload, dict) else {}), samples


def _images(samples: list[dict[str, Any]], data_dir: Path) -> list[np.ndarray]:
    images: list[np.ndarray] = []
    for sample in samples:
        path = data_dir / str(sample["image"])
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unable to read handwriting image: {path}")
        images.append(image)
    return images


def _metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def train(
    manifest_path: Path,
    artifact_path: Path,
    metadata_path: Path,
    seed: int,
    note: str = DEFAULT_NOTE,
) -> dict[str, Any]:
    payload, samples = _load(manifest_path)
    data_dir = manifest_path.parent
    splits = {
        name: [item for item in samples if item.get("split") == name]
        for name in ("train", "validation", "test")
    }
    for name, items in splits.items():
        if not items:
            raise ValueError(f"Missing '{name}' split in {manifest_path}")

    images = {name: _images(items, data_dir) for name, items in splits.items()}
    x_train = images["train"]
    y_train = [str(item["label"]) for item in splits["train"]]

    image_size, cell_size = (int(value) for value in MODEL_CONFIG.get("image_size", [64, 64]))
    pipeline = Pipeline(
        [
            (
                "hog",
                HOGFeatureExtractor(
                    image_size=image_size,
                    cell_size=int(MODEL_CONFIG.get("cell_size", 8)),
                    orientations=int(MODEL_CONFIG.get("orientations", 9)),
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=float(MODEL_CONFIG.get("C", 4.0)),
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    evaluated = {
        name: _metrics(
            [str(item["label"]) for item in splits[name]],
            list(pipeline.predict(images[name])),
        )
        for name in ("validation", "test")
    }
    evaluated["train"] = _metrics(y_train, list(pipeline.predict(x_train)))

    metadata: dict[str, Any] = {
        "name": "handwriting-medicine",
        "version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "method": str(MODEL_CONFIG.get("method", "hog-logistic-regression")),
        "labels": sorted(set(y_train)),
        "split_counts": {name: len(items) for name, items in splits.items()},
        "metrics": evaluated,
        "note": note,
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": pipeline, "version": metadata["version"], "labels": metadata["labels"]},
        artifact_path,
    )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / str(CONFIG.get("manifest", "data/handwriting/samples.json")),
    )
    parser.add_argument("--artifact", type=Path, default=ROOT / str(CONFIG["artifact"]))
    parser.add_argument("--metadata", type=Path, default=ROOT / str(CONFIG["metadata"]))
    parser.add_argument("--seed", type=int, default=int(CONFIG.get("seed", 20261128)))
    parser.add_argument("--note", default=DEFAULT_NOTE, help="Provenance note written to the metrics card.")
    args = parser.parse_args(argv)
    train(args.data, args.artifact, args.metadata, args.seed, args.note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
