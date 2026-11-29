"""Generate reproducible synthetic handwriting images for medicine names.

All text is derived from the authoritative medicine catalogue and rendered
with handwriting-style system fonts. No patient data or real prescriptions are
used. Output is deterministic for the seed in config/handwriting.yaml.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.services.medicines import get_repository

CONFIG = settings.handwriting
GENERATOR = CONFIG["generator"]
DATA_DIR = ROOT / str(CONFIG.get("data_dir", "data/handwriting"))
IMAGE_DIR = ROOT / str(CONFIG.get("images_dir", "data/handwriting/images"))
MANIFEST = ROOT / str(CONFIG.get("manifest", "data/handwriting/samples.json"))
SEED = int(CONFIG.get("seed", 20261128))


def find_fonts(preferred: list[str] | None = None) -> list[Path]:
    """Discover fonts, preferring handwriting styles when available."""
    preferred = [name.lower() for name in (preferred or GENERATOR.get("preferred_fonts", []))]
    roots = [
        Path("C:/Windows/Fonts"),
        Path("/usr/share/fonts"),
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts"),
    ]
    found: set[Path] = set()
    for root in roots:
        if root.is_dir():
            found.update(path for path in root.rglob("*") if path.suffix.lower() in (".ttf", ".otf"))
    def usable(path: Path) -> bool:
        try:
            font = ImageFont.truetype(str(path), 24)
            font.getbbox("Abc")
            return True
        except (OSError, ValueError):
            return False

    available = sorted((path for path in found if usable(path)), key=lambda path: str(path).lower())
    if not available:
        raise SystemExit("No usable TrueType/OpenType fonts found; cannot render handwriting samples.")

    def rank(path: Path) -> tuple[int, str]:
        name = path.name.lower()
        for index, wanted in enumerate(preferred):
            if name == wanted:
                return (0, f"{index:02d}:{name}")
        style = any(token in name for token in ("hand", "script", "comic", "print", "cursive"))
        return (1 if style else 2, name)

    return sorted(available, key=rank)


def _split_indices(count: int, rng: random.Random, validation: float, test: float) -> dict[int, str]:
    indices = list(range(count))
    rng.shuffle(indices)
    test_size = int(count * test)
    validation_size = int(count * validation)
    result = {index: "train" for index in indices}
    for index in indices[:test_size]:
        result[index] = "test"
    for index in indices[test_size : test_size + validation_size]:
        result[index] = "validation"
    return result


def render_word(
    text: str,
    font_path: Path,
    rng: random.Random,
    noise_rng: np.random.Generator,
    width: int,
    height: int,
    size_range: tuple[int, int],
    rotation_degrees: int,
    noise_sigma: float,
) -> np.ndarray:
    """Render one word crop with deterministic rotation and sensor noise."""
    size = rng.randint(int(size_range[0]), int(size_range[1]))
    font = ImageFont.truetype(str(font_path), size)
    canvas = Image.new("L", (width, height), color=255)
    draw = ImageDraw.Draw(canvas)
    while size > 10:
        box = draw.textbbox((0, 0), text, font=font)
        if box[2] - box[0] <= width * 0.88 and box[3] - box[1] <= height * 0.72:
            break
        size -= 2
        font = ImageFont.truetype(str(font_path), size)
    draw.text((width / 2, height / 2), text, font=font, fill=0, anchor="mm")

    angle = rng.uniform(-rotation_degrees, rotation_degrees)
    canvas = canvas.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=255)
    image = np.asarray(canvas, dtype=np.float32)
    if noise_sigma > 0:
        image = image + noise_rng.normal(0.0, noise_sigma, size=image.shape)
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(image, (3, 3), sigmaX=0.6)
    return np.clip(image, 0, 255).astype(np.uint8)


def build_samples(
    variants_per_name: int,
    fonts: list[Path],
    rng: random.Random,
    validation: float,
    test: float,
) -> dict[str, Any]:
    include_aliases = bool(GENERATOR.get("include_aliases", True))
    width, height = (int(value) for value in GENERATOR.get("image_size", [220, 72]))
    size_range = tuple(GENERATOR.get("font_size_range", [34, 52]))
    rotation = int(GENERATOR.get("rotation_degrees", 7))
    noise_sigma = float(GENERATOR.get("noise_sigma", 6.0))

    samples: list[dict[str, Any]] = []
    for medicine in get_repository().all():
        sources = list(medicine.search_names if include_aliases else [medicine.name])
        sources = [name for name in sources if len(name) > 2][:4] or [medicine.name]
        for index in range(variants_per_name):
            source = sources[index % len(sources)]
            font = fonts[rng.randrange(len(fonts))]
            image = render_word(
                source,
                font,
                rng,
                np.random.default_rng(SEED + len(samples)),
                width,
                height,
                size_range,
                rotation,
                noise_sigma,
            )
            filename = f"{len(samples) + 1:05d}.png"
            cv2.imwrite(str(IMAGE_DIR / filename), image)
            samples.append(
                {
                    "image": f"images/{filename}",
                    "text": source,
                    "label": medicine.name,
                    "font": font.name,
                    "operation": "handwritten-render",
                }
            )

    splits = _split_indices(len(samples), rng, validation, test)
    for index, sample in enumerate(samples):
        sample["split"] = splits[index]
    return {
        "metadata": {
            "description": "Synthetic handwriting-style medicine words from the catalogue.",
            "seed": SEED,
            "count": len(samples),
            "labels": sorted({sample["label"] for sample in samples}),
            "note": "Synthetic fonts only. Not real handwriting and not clinical data.",
        },
        "samples": samples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants-per-name", type=int, default=int(GENERATOR.get("variants_per_name", 12)))
    parser.add_argument("--output", type=Path, default=MANIFEST)
    parser.add_argument("--no-save", action="store_true", help="Print the split summary without writing files")
    args = parser.parse_args(argv)

    fonts = find_fonts(list(GENERATOR.get("preferred_fonts", [])))
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    payload = build_samples(
        args.variants_per_name,
        fonts,
        rng,
        float(GENERATOR.get("validation_fraction", 0.15)),
        float(GENERATOR.get("test_fraction", 0.15)),
    )
    counts = {
        split: sum(1 for item in payload["samples"] if item["split"] == split)
        for split in ("train", "validation", "test")
    }
    print(f"Fonts: {', '.join(path.name for path in fonts[:4])}")
    print(f"Generated {payload['metadata']['count']} synthetic handwriting samples: {counts}")
    print("Synthetic fonts only - not real handwriting and not clinical data.")
    if not args.no_save:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Manifest written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
