"""Stage 7 end-to-end checks: fixture images must not invent medicines.

The OCR path is exercised with Tesseract when it is installed. A text-only
variant runs everywhere so the grounding assertion is never silently skipped.
All fixtures are synthetic; nothing here is a clinical accuracy claim.
"""

from __future__ import annotations

import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.medicines import match_entities, normalize
from app.services.nlp import extract_entities
from app.services.ocr import available_engines, extract_text, preferred_preprocess_mode
from app.services.preprocess import preprocess_image

FIXTURES = ROOT / "tests" / "fixtures" / "ocr"
LABELS = json.loads((FIXTURES / "labels.json").read_text(encoding="utf-8"))["samples"]

# Ground truth for the synthetic fixtures, taken from labels.json. Only these
# medicines appear in the rendered text.
EXPECTED = {
    "demo_prescription.png": {"amoxicillin", "cetirizine", "paracetamol"},
    "typo_prescription.png": {"azithromycin", "paracetamol"},
    "short_prescription.png": {"amoxicillin"},
}

TESSERACT_AVAILABLE = bool(available_engines().get("tesseract"))

# Words the old matcher (min_score 0.0) snapped onto arbitrary catalogue rows.
NON_MEDICINE_WORDS = [
    "capsule",
    "tablet",
    "syrup",
    "injection",
    "nebulization",
    "diet",
    "normal",
    "high",
    "drop",
    "protein",
    "cbc",
    "review",
    "advice",
    "patient",
    "followup",
    "exercise",
    "flamex",
    "bilaxe",
    "denixil",
    "torax",
    "vasco",
    "qzxwvbq",
    "rest",
    "fluids",
    "week",
]


def _appears_in_ground_truth(name: str, text: str) -> bool:
    """Allow OCR-tolerant containment for misspelled fixture words."""
    target = normalize(name)
    if not target:
        return False
    haystack = normalize(text)
    if target in haystack:
        return True
    return any(
        SequenceMatcher(None, target, word).ratio() >= 0.85
        for word in haystack.split()
    )


def _scan_text(text: str) -> list[dict]:
    return match_entities(extract_entities(text))


def _scan_image(path: Path) -> list[dict]:
    mode = preferred_preprocess_mode("tesseract")
    processed, _, _ = preprocess_image(path.read_bytes(), mode=mode)
    ocr = extract_text(processed, "tesseract")
    return _scan_text(ocr.text)


def _no_medicine_image(path: Path) -> Path:
    image = Image.new("RGB", (760, 220), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:  # pragma: no cover - platform font fallback
        font = ImageFont.load_default()
    for index, line in enumerate(
        ["Rx", "Patient: Demo Patient", "Rest and fluids", "Review after one week"]
    ):
        draw.text((30, 24 + index * 40), line, fill="black", font=font)
    image.save(path)
    return path


def test_ground_truth_fixture_text_never_invents_medicines() -> None:
    for sample in LABELS:
        matches = _scan_text(sample["text"])
        for match in matches:
            if match["matched_name"] is None:
                continue
            assert _appears_in_ground_truth(
                match["generic_name"] or match["matched_name"], sample["text"]
            ), f"{sample['image']}: invented {match['matched_name']}"

        expected = EXPECTED[sample["image"]]
        returned = {
            normalize(match["generic_name"] or "")
            for match in matches
            if match["matched_name"] is not None
        }
        returned.discard("")
        assert returned == expected, sample["image"]


def test_no_medicine_text_returns_no_matches() -> None:
    matches = _scan_text("Rx\nAdvice: rest and fluids\nReview after one week")
    assert [match for match in matches if match["matched_name"] is not None] == []


@pytest.mark.skipif(not TESSERACT_AVAILABLE, reason="Tesseract is not installed")
def test_fixture_images_only_return_grounded_medicines() -> None:
    for sample in LABELS:
        path = FIXTURES / sample["image"]
        matches = _scan_image(path)

        for match in matches:
            if match["matched_name"] is None:
                continue
            # Every returned match (verified or not) must be traceable to the
            # ground-truth labels; the old matcher invented catalogue rows here.
            assert _appears_in_ground_truth(
                match["generic_name"] or match["matched_name"], sample["text"]
            ), f"{sample['image']}: invented {match['matched_name']}"

        returned = {
            normalize(match["generic_name"] or "")
            for match in matches
            if match["matched_name"] is not None
        }
        returned.discard("")
        assert returned == EXPECTED[sample["image"]], sample["image"]


@pytest.mark.skipif(not TESSERACT_AVAILABLE, reason="Tesseract is not installed")
def test_image_without_medicines_returns_no_medicines(tmp_path: Path) -> None:
    path = _no_medicine_image(tmp_path / "no_medicines.png")
    matches = _scan_image(path)
    assert [match for match in matches if match["matched_name"] is not None] == []


def test_non_medicine_crops_are_not_snapped_to_catalogue_entries() -> None:
    # Regression guard for the old min_score 0.0 behaviour: every unrelated
    # handwriting crop used to become whichever medicine scored highest.
    for word in NON_MEDICINE_WORDS:
        assert match_entities(
            {
                "medicine_names": [{"value": word, "confidence": 0.9}],
                "strengths": [],
                "frequencies": [],
                "durations": [],
                "forms": [],
            }
        )[0]["matched_name"] is None, word
