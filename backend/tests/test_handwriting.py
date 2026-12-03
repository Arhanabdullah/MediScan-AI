"""Phase H1 tests: synthetic handwriting data, classifier and OCR wiring."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.services.handwriting import segment_words
from app.services.ml import (
    HandwritingMedicineClassifier,
    get_handwriting_classifier,
    reset_handwriting_classifier,
    resolve_classifier_settings,
    set_handwriting_classifier,
)
from app.services.ml.handwriting_features import HOGFeatureExtractor, hog_features
from app.services.ocr import OCRRegistry, HandwritingEngine, extract_text, resolve_engine
from app.services.preprocess import preprocess_image
from config.loader import load_handwriting_config


class FakePipeline:
    classes_ = np.array(["Amoxicillin", "Paracetamol"])

    def predict_proba(self, values: list[np.ndarray]) -> np.ndarray:
        return np.array([[0.15, 0.85] for _ in values])


@pytest.fixture(autouse=True)
def _restore_classifier() -> None:
    yield
    set_handwriting_classifier(None)


def test_handwriting_config_is_loaded() -> None:
    config = load_handwriting_config()
    assert isinstance(config["enabled"], bool)
    assert config["seed"] == 20261128
    assert config["segmentation"]["max_words"] > 0
    assert config["candidate_prefix"]


def test_classifier_config_is_nested_and_selects_cnn() -> None:
    config = load_handwriting_config()
    classifier = config["classifier"]
    assert classifier["type"] == "torchvision_cnn"
    assert classifier["fallback_to_hog"] is True
    assert classifier["min_margin"] == pytest.approx(0.25)
    assert classifier["torch"]["arch"] == "resnet18"
    assert classifier["torch"]["min_score"] == pytest.approx(0.80)

    resolved = resolve_classifier_settings()
    assert resolved["type"] == "torchvision_cnn"
    assert resolved["min_score"] == pytest.approx(0.80)
    assert resolved["hog_min_score"] == pytest.approx(0.70)
    assert resolved["fallback_to_hog"] is True


def test_hog_features_are_fixed_length() -> None:
    image = np.zeros((80, 120), dtype=np.uint8)
    cv2.putText(image, "Rx", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
    descriptor = hog_features(image, image_size=64)
    assert descriptor.ndim == 1
    assert descriptor.shape[0] == 7 * 7 * 4 * 9
    transformer = HOGFeatureExtractor(image_size=64)
    assert transformer.transform([image, image]).shape == (2, descriptor.shape[0])


def test_classifier_respects_threshold_and_availability() -> None:
    classifier = HandwritingMedicineClassifier(
        FakePipeline(), {"version": "1.0"}, {"enabled": True, "min_score": 0.6}
    )
    assert classifier.available() is True
    assert classifier.predict(np.zeros((10, 10), dtype=np.uint8)) == ("Paracetamol", 0.85)

    strict = HandwritingMedicineClassifier(FakePipeline(), {}, {"enabled": True, "min_score": 0.9})
    assert strict.predict(np.zeros((10, 10), dtype=np.uint8)) is None
    assert HandwritingMedicineClassifier(None).predict(np.zeros((10, 10), dtype=np.uint8)) is None


def test_segmentation_finds_a_rendered_word() -> None:
    image = np.full((72, 220), 255, dtype=np.uint8)
    cv2.putText(image, "Paracetamol", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    crops = segment_words(image, settings.handwriting["segmentation"])
    assert crops
    assert all(crop.image.ndim == 2 and crop.image.size > 0 for crop in crops)


@pytest.mark.parametrize(
    "filename",
    ["demo_prescription.png", "short_prescription.png", "typo_prescription.png"],
)
def test_segmentation_uses_fixture_images(filename: str) -> None:
    image = cv2.imread(str(ROOT / "tests" / "fixtures" / "ocr" / filename))
    assert image is not None
    crops = segment_words(image)
    assert crops
    assert len(crops) <= settings.handwriting["segmentation"]["max_words"]
    assert all(crop.image.ndim == 2 and crop.image.size > 0 for crop in crops)
    assert all(crop.width > 0 and crop.height > 0 for crop in crops)


def test_segmentation_returns_multiline_crops_in_reading_order() -> None:
    image = np.full((500, 900, 3), 255, dtype=np.uint8)
    lines = [
        ("Aspirin 75 mg", (30, 80)),
        ("Metformin 500 mg", (40, 240)),
        ("Atorvastatin 10 mg", (25, 400)),
    ]
    for text, (x, y) in lines:
        cv2.putText(
            image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2
        )

    crops = segment_words(image)
    buckets: dict[int, list] = {0: [], 1: [], 2: []}
    for crop in crops:
        bucket = 0 if crop.y < 160 else 1 if crop.y < 320 else 2
        buckets[bucket].append(crop)

    assert all(buckets[index] for index in range(3))
    for bucket in buckets.values():
        assert [crop.x for crop in bucket] == sorted(crop.x for crop in bucket)
    centers = [
        max(crop.y + crop.height / 2 for crop in buckets[index])
        for index in range(3)
    ]
    assert centers == sorted(centers)


def test_segmentation_budget_prefers_large_dense_words_over_raster_order() -> None:
    image = np.full((320, 800, 3), 255, dtype=np.uint8)
    cv2.putText(image, "tiny", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
    cv2.putText(image, "Paracetamol", (100, 250), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 3)

    crops = segment_words(image, {"max_words": 1, "min_word_width": 5, "min_word_height": 5})
    assert len(crops) == 1
    assert crops[0].width > 150
    assert crops[0].y > 150


def test_segmentation_removes_ruled_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.full((300, 900, 3), 255, dtype=np.uint8)
    cv2.line(image, (20, 200), (880, 200), (0, 0, 0), 2)
    cv2.putText(image, "Paracetamol", (80, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)

    debug_dir = tmp_path / "debug"
    monkeypatch.setenv("SEGMENT_DEBUG_DIR", str(debug_dir))
    crops = segment_words(image)

    assert crops
    assert all(crop.width < 0.7 * image.shape[1] for crop in crops)
    assert all(crop.y < 180 for crop in crops)
    assert (debug_dir / "annotated.png").is_file()
    assert len(list(debug_dir.glob("crop_*.png"))) == len(crops)


def test_generator_writes_disjoint_synthetic_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import generate_handwriting_data as generator

    monkeypatch.setattr(generator, "IMAGE_DIR", tmp_path / "images")
    manifest = tmp_path / "samples.json"
    generator.main(["--variants-per-name", "1", "--output", str(manifest)])

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    splits = {item["split"] for item in payload["samples"]}
    assert splits == {"train", "validation", "test"}
    assert (tmp_path / payload["samples"][0]["image"]).is_file()
    assert all(item["label"] for item in payload["samples"])


def test_ocr_engine_is_registered_and_fails_safe_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(settings.handwriting, "enabled", False)
    set_handwriting_classifier(None)
    assert "handwriting" in OCRRegistry.names()
    assert isinstance(resolve_engine("handwriting"), HandwritingEngine)
    assert get_handwriting_classifier().available() is False
    result = extract_text(np.zeros((40, 40), dtype=np.uint8), "handwriting")
    assert result.engine == "handwriting-unavailable"
    reset_handwriting_classifier()


def test_handwriting_engine_uses_injected_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(settings.handwriting, "enabled", True)
    set_handwriting_classifier(
        HandwritingMedicineClassifier(FakePipeline(), {}, {"enabled": True, "min_score": 0.5})
    )
    image = np.full((72, 220), 255, dtype=np.uint8)
    cv2.putText(image, "Paracetamol", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    result = extract_text(image, "handwriting")
    assert result.engine == "handwriting"
    assert "Paracetamol" in result.text
    assert result.text.startswith(settings.handwriting["candidate_prefix"])


def test_preprocess_supports_handwriting_mode() -> None:
    buffer = __import__("io").BytesIO()
    from PIL import Image

    Image.new("RGB", (80, 40), "white").save(buffer, format="PNG")
    processed = preprocess_image(buffer.getvalue(), mode="handwriting")
    assert processed.image.ndim == 2


def test_training_writes_artifact_and_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import generate_handwriting_data as generator
    from scripts.train_handwriting_matcher import train as train_classifier

    images = tmp_path / "images"
    monkeypatch.setattr(generator, "IMAGE_DIR", images)
    manifest = tmp_path / "samples.json"
    generator.main(["--variants-per-name", "2", "--output", str(manifest)])

    artifact = tmp_path / "classifier.joblib"
    metadata_path = tmp_path / "metrics.json"
    metadata = train_classifier(manifest, artifact, metadata_path, seed=42)

    assert artifact.is_file()
    assert metadata["metrics"]["test"]["accuracy"] >= 0.0
    assert metadata["labels"]


def test_background_crops_can_be_added_to_manifest(tmp_path: Path) -> None:
    from scripts.prepare_rxhand_dataset import (
        BACKGROUND_LABEL,
        build_manifest,
        load_background_rows,
    )

    background_dir = tmp_path / "background"
    background_dir.mkdir()
    for index in range(3):
        cv2.imwrite(str(background_dir / f"bg-{index}.png"), np.full((40, 80), 255, np.uint8))

    rows = load_background_rows(background_dir)
    assert len(rows) == 3
    assert all(row["label"] == BACKGROUND_LABEL for row in rows)

    manifest = build_manifest(
        rows,
        min_count=2,
        validation_fraction=0.15,
        test_fraction=0.15,
        seed=1,
    )
    assert {sample["label"] for sample in manifest["samples"]} == {BACKGROUND_LABEL}


def test_background_crop_script_writes_crops_and_index(tmp_path: Path) -> None:
    from scripts.make_background_crops import make_background_crops

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image = np.full((72, 220), 255, dtype=np.uint8)
    cv2.putText(image, "Rx 123", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    cv2.imwrite(str(image_dir / "page.png"), image)

    output_dir = tmp_path / "crops"
    rows = make_background_crops(image_dir, output_dir)
    assert rows
    assert (output_dir / "crops.csv").is_file()
    assert all((output_dir / row["crop"]).is_file() for row in rows)


def test_train_cnn_cli_accepts_background_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import train_handwriting_cnn as trainer

    captured: dict[str, object] = {}

    def fake_train(*args: object, **kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(trainer, "train", fake_train)
    assert trainer.main(["--include-background", str(tmp_path)]) == 0
    assert captured["include_background"] == tmp_path


def test_rxhand_manifest_builder_creates_all_splits() -> None:
    from scripts.prepare_rxhand_dataset import build_manifest

    rows = [
        {"image": f"P{i:04d}.jpg", "label": "napa", "source_text": "Napa"}
        for i in range(10)
    ]
    rows += [
        {"image": f"Q{i:04d}.jpg", "label": "omeprazole", "source_text": "Omeprazole"}
        for i in range(10)
    ]
    payload = build_manifest(
        rows,
        min_count=5,
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=1,
    )
    assert payload["metadata"]["class_count"] == 2
    assert payload["metadata"]["split_counts"]["train"] > 0
    assert {sample["split"] for sample in payload["samples"]} == {"train", "validation", "test"}
