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
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def normalized_label(value: str) -> str:
    """Normalise transcribed text into a stable class name."""
    return " ".join(value.strip().lower().split())


def load_rows(
    csv_path: Path,
    images_dir: Path,
    group_column: str | None = None,
) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "Images" not in reader.fieldnames or "Text" not in reader.fieldnames:
            raise ValueError("CSV must contain 'Images' and 'Text' columns.")
        detected_group = detect_group_column(reader.fieldnames, group_column)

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
            record = {
                "image": image_path.resolve().as_posix(),
                "label": label,
                "source_text": (row.get("Text") or "").strip(),
            }
            if detected_group:
                record["group"] = (row.get(detected_group) or "").strip()
            rows.append(record)
    if missing:
        raise ValueError(f"{len(missing)} labelled images were not found, e.g. {missing[:3]}")
    if not rows:
        raise ValueError(f"No usable rows found in {csv_path}")
    return rows


GROUP_COLUMN_CANDIDATES = (
    "writer_id",
    "writer",
    "writer_name",
    "writer id",
    "prescription_id",
    "prescription id",
    "prescription",
    "patient_id",
    "patient id",
    "patient",
)


def detect_group_column(
    fieldnames: list[str] | None,
    preferred: str | None = None,
) -> str | None:
    """Find a writer/prescription id column so splits cannot leak a writer."""
    if not fieldnames:
        return None
    normalised = {str(name).strip().lower(): name for name in fieldnames}
    if preferred:
        match = normalised.get(str(preferred).strip().lower())
        if match is None:
            raise ValueError(
                f"Group column '{preferred}' not found. Available columns: "
                f"{', '.join(str(name) for name in fieldnames)}"
            )
        return match
    for candidate in GROUP_COLUMN_CANDIDATES:
        if candidate in normalised:
            return normalised[candidate]
    return None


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


def _group_key(row: dict[str, str]) -> str:
    value = str(row.get("group") or "").strip()
    return value or f"image::{row['image']}"


def _split_rows_by_group(
    rows: list[dict[str, str]],
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> list[dict[str, str]]:
    """Assign whole writer/prescription groups to a single split."""
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[_group_key(row)].append(row)

    group_ids = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    total = len(rows)
    target_test = max(1, int(round(total * test_fraction)))
    target_validation = max(1, int(round(total * validation_fraction)))
    if target_test + target_validation >= total:
        target_test = 1
        target_validation = 1

    assignments: dict[str, str] = {}
    test_count = validation_count = 0
    start = 0
    if len(group_ids) >= 3:
        assignments[group_ids[0]] = "test"
        test_count = len(grouped[group_ids[0]])
        assignments[group_ids[1]] = "validation"
        validation_count = len(grouped[group_ids[1]])
        start = 2

    for group_id in group_ids[start:]:
        size = len(grouped[group_id])
        remaining = total - test_count - validation_count - size
        if test_count < target_test and remaining >= target_validation + 1:
            assignments[group_id] = "test"
            test_count += size
        elif validation_count < target_validation and remaining >= 1:
            assignments[group_id] = "validation"
            validation_count += size
        else:
            assignments[group_id] = "train"

    labels = sorted({row["label"] for row in rows})
    for label in labels:
        if any(
            assignments[group_id] == "train" and any(
                row["label"] == label for row in grouped[group_id]
            )
            for group_id in group_ids
        ):
            continue
        candidates = [
            group_id
            for group_id in group_ids
            if assignments[group_id] != "train"
            and any(row["label"] == label for row in grouped[group_id])
        ]
        if not candidates:
            raise ValueError(
                f"Unable to keep label '{label}' in train when splitting by "
                "writer/prescription. Add more rows for that label."
            )
        assignments[min(candidates, key=lambda item: len(grouped[item]))] = "train"

    for split in ("test", "validation"):
        if split in assignments.values():
            continue
        movable = [
            group_id
            for group_id in group_ids
            if assignments[group_id] == "train"
        ]
        if not movable:
            raise ValueError(
                "Not enough distinct writer/prescription groups to build "
                "train, validation and test splits."
            )
        assignments[movable[-1]] = split

    return [
        {**row, "split": assignments[_group_key(row)]}
        for row in rows
    ]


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
    kept_labels: list[str] = []
    eligible_rows: list[dict[str, str]] = []

    for label in sorted(by_label):
        items = list(by_label[label])
        if len(items) < min_count:
            continue
        kept_labels.append(label)
        eligible_rows.extend(items)

    if not eligible_rows:
        raise ValueError("No class reached --min-count; lower it or add more labelled images.")

    grouped_split = any(str(row.get("group") or "").strip() for row in eligible_rows)
    if grouped_split:
        samples = _split_rows_by_group(
            eligible_rows,
            validation_fraction,
            test_fraction,
            seed,
        )
        split_strategy = "writer_or_prescription_group"
    else:
        samples = []
        for label in kept_labels:
            items = list(by_label[label])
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
        split_strategy = "image"

    if not samples:
        raise ValueError("No class could be split into train/validation/test.")

    splits = {
        name: sum(1 for item in samples if item["split"] == name)
        for name in ("train", "validation", "test")
    }
    missing_splits = [name for name, count in splits.items() if count == 0]
    if missing_splits:
        raise ValueError(
            "Manifest would have no samples for split(s): "
            f"{', '.join(missing_splits)}. Add more labelled rows or writers."
        )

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
            "split_strategy": split_strategy,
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
        "--group-column",
        default=None,
        help=(
            "CSV column with writer/prescription ids. Auto-detected when omitted; "
            "when unavailable the split is by image only."
        ),
    )
    parser.add_argument(
        "--include-background",
        type=Path,
        default=None,
        metavar="DIR",
        help="Add sorted crop images from DIR as the __background__ class",
    )
    args = parser.parse_args(argv)

    rows = load_rows(args.csv, args.images, args.group_column)
    if not any(str(row.get("group") or "").strip() for row in rows):
        print(
            "WARNING: no writer/prescription id column found; splitting by image "
            "only, so the same writer can appear in train and test.",
            file=sys.stderr,
        )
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
