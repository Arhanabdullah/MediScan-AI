"""Save real segment_words() crops for manual background-class sorting.

This script writes crops to an output directory plus a ``crops.csv`` index so
printed text, numbers, signatures and ruled-line crops can be reviewed before
being passed to ``prepare_rxhand_dataset.py --include-background DIR``. The
input images are read-only; nothing is committed to the repository.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.services.handwriting import segment_words  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def make_background_crops(
    image_dir: Path,
    output_dir: Path,
    config: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Segment every image in ``image_dir`` and save the crops for review."""
    if not image_dir.is_dir():
        raise ValueError(f"Input directory not found: {image_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir = output_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    segmentation = dict(config or settings.handwriting.get("segmentation", {}))
    rows: list[dict[str, str]] = []
    for source in sorted(image_dir.iterdir()):
        if not source.is_file() or source.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            continue
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", source.stem)
        annotated = image.copy()
        for index, crop in enumerate(segment_words(image, segmentation), start=1):
            filename = f"{stem}_{index:03d}.png"
            cv2.imwrite(str(output_dir / filename), crop.image)
            cv2.rectangle(
                annotated,
                (crop.x, crop.y),
                (crop.x + crop.width, crop.y + crop.height),
                (0, 255, 0),
                2,
            )
            rows.append(
                {
                    "crop": filename,
                    "source_image": source.name,
                    "index": str(index),
                    "x": str(crop.x),
                    "y": str(crop.y),
                    "width": str(crop.width),
                    "height": str(crop.height),
                }
            )
        cv2.imwrite(str(annotated_dir / f"{stem}.png"), annotated)

    index_path = output_dir / "crops.csv"
    with index_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["crop", "source_image", "index", "x", "y", "width", "height"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Folder of prescription images")
    parser.add_argument("--output", type=Path, required=True, help="Folder for sorted crops")
    args = parser.parse_args(argv)
    rows = make_background_crops(args.input, args.output)
    print(f"Saved {len(rows)} crops to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
