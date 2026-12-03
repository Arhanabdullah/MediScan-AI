"""Convert an RxHand-style CSV label file into a handwriting training manifest.

The CSV must have ``Images`` and ``Text`` columns. Labels are lowercased so case
variants become one class. Classes below ``--min-count`` are skipped because a
word classifier cannot learn them reliably. Image paths in the manifest are
absolute; the original images are never copied into the repository. Use
``--include-background DIR`` to add sorted non-medicine crops as the
``__background__`` class.

Example (from backend/):
    python scripts/prepare_rxhand_dataset.py \
      --csv "../RxHand Original/Prescription_Labels.csv" \
      --images "../RxHand Original/RxHand-Handwritten Prescription Word Image Dataset" \
      --output "data/handwriting/rxhand_manifest.json" \
      --min-count 10
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def normalized_label(value: str) -> str:
    """Normalise transcribed text into a stable class name."""
    return " ".join(value.strip().lower().split())


def load_rows(csv_path: Path, images_dir: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "Images" not in reader.fieldnames or "Text" not in reader.fieldnames:
            raise ValueError("CSV must contain 'Images' and 'Text' columns.")

        rows: list[dict[str, str]] = []
        missing: list[str] = []
        for row in reader:
            filename = (row.get("Images") or "").strip()
            label = normalized_label(row.get("Text") or "")
            if not filename or not label:
                continue
            image_path = images_dir / filename
            if not image_path.is_file():
                missing.append(filename)
                continue
            rows.append(
                {
                    "image": image_path.resolve().as_posix(),
                    "label": label,
                    "source_text": (row.get("Text") or "").strip(),
                }
            )
    if missing:
        raise ValueError(f"{len(missing)} labelled images were not found, e.g. {missing[:3]}")
    if not rows:
        raise ValueError(f"No usable rows found in {csv_path}")
    return rows


BACKGROUND_LABEL = "__background__"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_background_rows(directory: Path) -> list[dict[str, str]]:
    """List sorted crop images as non-medicine ``__background__`` samples."""
    if not directory.is_dir():
        raise ValueError(f"Background directory not found: {directory}")
    rows: list[dict[str, str]] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            rows.append(
                {
                    "image": path.resolve().as_posix(),
                    "label": BACKGROUND_LABEL,
                    "source_text": f"background: {path.name}",
                }
            )
    if not rows:
        raise ValueError(f"No crop images found in {directory}")
    return rows


def build_manifest(
    rows: list[dict[str, str]],
    min_count: int,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, Any]:
    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)

    rng = random.Random(seed)
    samples: list[dict[str, str]] = []
    kept_labels: list[str] = []

    for label in sorted(by_label):
        items = list(by_label[label])
        if len(items) < min_count:
            continue
        rng.shuffle(items)
        n_test = max(1, int(len(items) * test_fraction))
        n_validation = max(1, int(len(items) * validation_fraction))
        if n_test + n_validation >= len(items):
            continue

        for index, item in enumerate(items):
            if index < n_test:
                split = "test"
            elif index < n_test + n_validation:
                split = "validation"
            else:
                split = "train"
            samples.append(
                {
                    "image": item["image"],
                    "label": label,
                    "source_text": item["source_text"],
                    "split": split,
                }
            )
        kept_labels.append(label)

    if not samples:
        raise ValueError("No class reached --min-count; lower it or add more labelled images.")

    splits = {name: sum(1 for item in samples if item["split"] == name) for name in ("train", "validation", "test")}
    return {
        "metadata": {
            "source": "RxHand handwritten word images",
            "note": (
                "Labels are transcribed word text, not canonical medicine names. "
                "The downstream fuzzy matcher maps predictions to the medicine catalogue."
            ),
            "seed": seed,
            "min_count": min_count,
            "class_count": len(kept_labels),
            "split_counts": splits,
            "total_rows": len(rows),
        },
        "samples": samples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-count", type=int, default=10)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-background",
        type=Path,
        default=None,
        metavar="DIR",
        help="Add sorted crop images from DIR as the __background__ class",
    )
    args = parser.parse_args(argv)

    rows = load_rows(args.csv, args.images)
    if args.include_background is not None:
        rows.extend(load_background_rows(args.include_background))
    payload = build_manifest(
        rows,
        args.min_count,
        args.validation_fraction,
        args.test_fraction,
        args.seed,
    )
    payload["metadata"]["background_count"] = sum(
        1 for row in rows if row["label"] == BACKGROUND_LABEL
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload["metadata"], indent=2))
    print(f"Manifest written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
