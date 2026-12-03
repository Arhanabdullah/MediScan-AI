"""Stage 4 tests: letterbox preprocessing, grouped splits and crop evaluation."""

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

from app.services.ml.handwriting_cnn import DEFAULT_PAD_VALUE, letterbox_image


def test_letterbox_preserves_aspect_ratio_and_pads_white() -> None:
    image = np.zeros((40, 100, 3), dtype=np.uint8)

    output = letterbox_image(image, 64)

    assert output.shape == (64, 64, 3)
    assert output.dtype == np.uint8
    # A 100x40 image becomes 64x26; the top and bottom bands stay white.
    assert np.all(output[0, :, :] == DEFAULT_PAD_VALUE)
    assert np.all(output[-1, :, :] == DEFAULT_PAD_VALUE)
    ink_rows = np.flatnonzero((output < 128).any(axis=(1, 2)))
    assert ink_rows.size == 26
    assert ink_rows[0] == (64 - 26) // 2


def test_letterbox_accepts_rgb_input_for_training() -> None:
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    output = letterbox_image(image, (32, 64), input_bgr=False)
    assert output.shape == (64, 32, 3)


def test_group_split_never_leaks_a_writer_across_splits() -> None:
    from scripts.prepare_rxhand_dataset import build_manifest

    rows = []
    for writer in range(8):
        for index in range(5):
            rows.append(
                {
                    "image": f"w{writer}-{index}.png",
                    "label": "paracetamol" if index % 2 else "omeprazole",
                    "source_text": "Synthetic",
                    "group": f"writer-{writer}",
                }
            )

    payload = build_manifest(
        rows,
        min_count=5,
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=7,
    )

    assert payload["metadata"]["split_strategy"] == "writer_or_prescription_group"
    split_by_group: dict[str, set[str]] = {}
    for sample in payload["samples"]:
        writer = sample["image"].split("-")[0]
        split_by_group.setdefault(writer, set()).add(sample["split"])
    assert all(len(splits) == 1 for splits in split_by_group.values())
    assert {sample["split"] for sample in payload["samples"]} == {
        "train",
        "validation",
        "test",
    }


def test_load_rows_detects_writer_column(tmp_path: Path) -> None:
    from scripts.prepare_rxhand_dataset import load_rows

    images = tmp_path / "images"
    images.mkdir()
    for index in range(3):
        cv2.imwrite(str(images / f"{index}.png"), np.full((20, 30), 255, np.uint8))
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text(
        "Images,Text,Writer ID\n"
        "0.png,Paracetamol,W1\n"
        "1.png,Omeprazole,W2\n"
        "2.png,Paracetamol,W1\n",
        encoding="utf-8",
    )

    rows = load_rows(csv_path, images)

    assert [row["group"] for row in rows] == ["W1", "W2", "W1"]


def test_crop_labels_accept_mapping_and_samples(tmp_path: Path) -> None:
    from scripts.evaluate_handwriting import load_crop_labels

    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        json.dumps({"page.png": ["paracetamol", "cetirizine"]}),
        encoding="utf-8",
    )
    assert load_crop_labels(mapping)[0]["labels"] == [
        "paracetamol",
        "cetirizine",
    ]

    samples = tmp_path / "samples.json"
    samples.write_text(
        json.dumps(
            {
                "samples": [
                    {"image": "page.png", "medicines": "paracetamol; cetirizine"}
                ]
            }
        ),
        encoding="utf-8",
    )
    assert load_crop_labels(samples)[0]["labels"] == [
        "paracetamol",
        "cetirizine",
    ]


def test_evaluate_crops_reports_precision_and_false_positive_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import evaluate_handwriting

    image_path = tmp_path / "page.png"
    cv2.imwrite(str(image_path), np.full((60, 200, 3), 255, np.uint8))
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps({"page.png": ["paracetamol"]}), encoding="utf-8"
    )

    class FakeCrop:
        def __init__(self, value: int) -> None:
            self.image = np.full((4, 4), value, dtype=np.uint8)

    predictions = {1: ("paracetamol", 0.9), 2: ("omeprazole", 0.8), 3: None}

    class FakeClassifier:
        def predict(self, image: np.ndarray) -> tuple[str, float] | None:
            return predictions[int(image[0, 0])]

    monkeypatch.setattr(
        evaluate_handwriting,
        "segment_words",
        lambda image, config=None: [FakeCrop(1), FakeCrop(2), FakeCrop(3)],
    )
    monkeypatch.setattr(
        evaluate_handwriting,
        "_build_classifier",
        lambda *args, **kwargs: FakeClassifier(),
    )

    result = evaluate_handwriting.evaluate_crops(
        tmp_path,
        labels_path,
        tmp_path / "model.pt",
    )

    assert result["crop_count"] == 3
    assert result["accepted_crop_count"] == 2
    assert result["correct_crop_count"] == 1
    assert result["false_positive_crop_count"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert result["accuracy"] == pytest.approx(1 / 3, abs=1e-4)
