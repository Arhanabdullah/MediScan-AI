"""Integration tests for the lazy handwriting classifier adapter and CNN loader."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.services.ml import (
    HandwritingClassifier,
    HandwritingMedicineClassifier,
    get_handwriting_classifier,
    load_handwriting_artifact,
    reset_handwriting_classifier,
    resolve_classifier_settings,
    set_handwriting_classifier,
)
from app.services.ml import handwriting_classifier
from app.services.ocr import extract_text

VALID_IMAGE = np.zeros((10, 10), dtype=np.uint8)


class FakePipeline:
    def __init__(self, probabilities: tuple[float, ...] = (0.15, 0.85)) -> None:
        self.classes_ = np.asarray(["alpha", "beta"])
        self.probabilities = np.asarray(probabilities, dtype=np.float32)

    def predict_proba(self, values: list[np.ndarray]) -> np.ndarray:
        return np.tile(self.probabilities, (len(values), 1))


class BrokenPipeline:
    classes_ = np.asarray(["alpha", "beta"])

    def predict_proba(self, values: list[np.ndarray]) -> np.ndarray:
        raise RuntimeError("synthetic pipeline failure")


@pytest.fixture(autouse=True)
def _clear_classifier_state() -> None:
    reset_handwriting_classifier()
    yield
    reset_handwriting_classifier()


def test_classifier_alias_remains_available() -> None:
    assert HandwritingClassifier is HandwritingMedicineClassifier


def test_cnn_and_hog_thresholds_are_resolved_separately() -> None:
    settings_payload = resolve_classifier_settings(
        {
            "classifier": {
                "type": "torchvision_cnn",
                "min_score": 0.4,
                "torch": {
                    "min_score": 0.6,
                    "artifact": "data/models/cnn.pt",
                },
            }
        }
    )
    assert settings_payload["min_score"] == pytest.approx(0.6)
    assert settings_payload["hog_min_score"] == pytest.approx(0.4)


def test_adapter_loads_lazily_caches_and_uses_effective_settings() -> None:
    calls: list[str] = []

    def loader() -> tuple[FakePipeline, dict[str, object]]:
        calls.append("load")
        return (
            FakePipeline(),
            {
                "type": "hog_logreg",
                "artifact": "data/models/hog.joblib",
                "metadata": "data/models/hog.json",
                "min_score": 0.5,
                "torch": {},
            },
        )

    classifier = HandwritingClassifier(
        config={"enabled": True, "min_score": 0.99},
        loader=loader,
        metadata_loader=lambda _: {"version": "test-version"},
    )

    assert calls == []
    assert classifier.available() is True
    assert calls == ["load"]
    assert classifier.predict(VALID_IMAGE) == ("beta", 0.85)
    assert calls == ["load"]

    info = classifier.info()
    assert info["version"] == "test-version"
    assert info["classifier_type"] == "hog_logreg"
    assert info["threshold"] == pytest.approx(0.5)


def test_adapter_applies_threshold_and_maps_class_indices() -> None:
    classifier = HandwritingClassifier(
        FakePipeline((0.25, 0.75)),
        config={"enabled": True, "min_score": 0.8},
    )
    assert classifier.predict(VALID_IMAGE) is None

    lower_threshold = HandwritingClassifier(
        FakePipeline((0.25, 0.75)),
        config={"enabled": True, "min_score": 0.5},
    )
    assert lower_threshold.predict(VALID_IMAGE) == ("beta", 0.75)

    nested_threshold = HandwritingClassifier(
        FakePipeline((0.25, 0.75)),
        config={
            "enabled": True,
            "classifier": {"type": "hog_logreg", "min_score": 0.8},
        },
    )
    assert nested_threshold.predict(VALID_IMAGE) is None


def test_adapter_requires_margin_and_discards_background() -> None:
    ambiguous = HandwritingClassifier(
        FakePipeline((0.45, 0.55)),
        config={"enabled": True, "min_score": 0.5},
    )
    assert ambiguous.predict(VALID_IMAGE) is None

    permissive = HandwritingClassifier(
        FakePipeline((0.45, 0.55)),
        config={"enabled": True, "min_score": 0.5, "min_margin": 0.05},
    )
    assert permissive.predict(VALID_IMAGE) == ("beta", 0.55)

    class BackgroundPipeline(FakePipeline):
        def __init__(self) -> None:
            super().__init__((0.9, 0.1))
            self.classes_ = np.asarray(["__background__", "Paracetamol"])

    background = HandwritingClassifier(
        BackgroundPipeline(),
        config={"enabled": True, "min_score": 0.5},
    )
    assert background.predict(VALID_IMAGE) is None


def test_default_classifier_thresholds_are_strict() -> None:
    resolved = resolve_classifier_settings({"enabled": True})
    assert resolved["min_score"] == pytest.approx(0.70)
    assert resolved["min_margin"] == pytest.approx(0.25)


def test_adapter_rejects_empty_and_malformed_images() -> None:
    classifier = HandwritingClassifier(
        FakePipeline(),
        config={"enabled": True, "min_score": 0.5},
    )
    assert classifier.predict(None) is None  # type: ignore[arg-type]
    assert classifier.predict(np.zeros((0, 0), dtype=np.uint8)) is None
    assert classifier.predict(np.zeros((4, 4, 2), dtype=np.uint8)) is None
    assert classifier.predict("not-an-image") is None  # type: ignore[arg-type]


def test_adapter_survives_backend_prediction_errors() -> None:
    classifier = HandwritingClassifier(
        BrokenPipeline(),
        config={"enabled": True, "min_score": 0.5},
    )
    assert classifier.available() is True
    assert classifier.predict(VALID_IMAGE) is None


def test_missing_torch_checkpoint_fails_safe(tmp_path: Path) -> None:
    assert load_handwriting_artifact(tmp_path / "missing.pt") is None


def test_torch_checkpoint_maps_labels_and_uses_configured_image_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    from app.services.ml import handwriting_cnn

    class DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(3, 2)

        def forward(self, values: object) -> object:
            return self.fc(values.mean(dim=(2, 3)))  # type: ignore[attr-defined]

    checkpoint = {
        "arch": "resnet18",
        "labels": ["beta", "alpha"],  # deliberately inconsistent with class_to_idx
        "class_to_idx": {"alpha": 0, "beta": 1},
        "state_dict": DummyModel().state_dict(),
        "image_size": 64,
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "temperature": 2.5,
    }
    artifact = tmp_path / "handwriting.pt"
    artifact.write_bytes(b"not-read-by-the-mock")

    monkeypatch.setattr(
        handwriting_cnn,
        "_safe_torch_load",
        lambda path, torch_module: checkpoint,
    )
    monkeypatch.setattr(
        handwriting_cnn,
        "create_model",
        lambda arch, num_classes, pretrained=False: DummyModel(),
    )

    backend = load_handwriting_artifact(
        artifact,
        {"arch": "resnet18", "image_size": 128, "device": "cpu"},
    )
    assert backend is not None
    assert backend.classes_.tolist() == ["alpha", "beta"]
    assert backend.image_size == 128
    assert backend.temperature == pytest.approx(2.5)
    assert backend.predict_proba([np.zeros((8, 8), dtype=np.uint8)]).shape == (1, 2)

    adapter = HandwritingClassifier(
        backend,
        metadata={"version": "cnn-test"},
        config={
            "enabled": True,
            "classifier": {
                "type": "torchvision_cnn",
                "min_score": 0.3,
                "torch": {
                    "arch": "resnet18",
                    "artifact": str(artifact),
                    "metadata": str(tmp_path / "handwriting.json"),
                },
            },
        },
    )
    info = adapter.info()
    assert info["classifier_type"] == "torchvision_cnn"
    assert info["architecture"] == "resnet18"
    assert info["device"] == "cpu"
    assert info["image_size"] == 128
    assert info["threshold"] == pytest.approx(0.3)


def test_torch_predict_proba_applies_temperature() -> None:
    torch = pytest.importorskip("torch")
    from app.services.ml import handwriting_cnn

    class ConstantModel(torch.nn.Module):
        def forward(self, values: object) -> object:
            return torch.tensor([2.0, 0.0], device=values.device).repeat(values.size(0), 1)  # type: ignore[attr-defined]

    backend = handwriting_cnn.TorchHandwritingClassifier(
        ConstantModel(),
        ["alpha", "beta"],
        config={"temperature": 2.0, "device": "cpu"},
    )
    probabilities = backend.predict_proba([VALID_IMAGE])[0]
    expected = torch.softmax(torch.tensor([1.0, 0.0]), dim=0).numpy()
    assert np.allclose(probabilities, expected, atol=1e-6)


def test_validation_temperature_fit_is_positive() -> None:
    torch = pytest.importorskip("torch")
    from scripts.train_handwriting_cnn import _fit_temperature

    logits = torch.tensor([[2.0, 0.0], [0.2, 1.8], [1.5, 0.1]])
    targets = torch.tensor([0, 1, 0])
    temperature = _fit_temperature(logits, targets, torch)
    assert 0 < temperature < 10


def test_torch_checkpoint_without_labels_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    from app.services.ml import handwriting_cnn

    artifact = tmp_path / "handwriting.pt"
    artifact.write_bytes(b"not-read-by-the-mock")
    monkeypatch.setattr(
        handwriting_cnn,
        "_safe_torch_load",
        lambda path, torch_module: {
            "arch": "resnet18",
            "state_dict": {},
        },
    )
    assert load_handwriting_artifact(artifact, {"device": "cpu"}) is None


def test_cnn_request_falls_back_to_working_hog_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hog_artifact = tmp_path / "hog.joblib"
    hog_metadata = tmp_path / "hog.json"
    monkeypatch.setattr(
        handwriting_classifier,
        "CONFIG",
        {
            "enabled": True,
            "classifier": {
                "type": "torchvision_cnn",
                "artifact": str(hog_artifact),
                "metadata": str(hog_metadata),
                "min_score": 0.4,
                "fallback_to_hog": True,
                "torch": {
                    "arch": "resnet18",
                    "artifact": str(tmp_path / "missing.pt"),
                    "metadata": str(tmp_path / "missing.json"),
                    "min_score": 0.6,
                },
            },
        },
    )
    monkeypatch.setattr(
        handwriting_classifier,
        "load_handwriting_artifact",
        lambda artifact, config=None: None,
    )
    monkeypatch.setattr(
        handwriting_classifier,
        "_load_joblib",
        lambda path: FakePipeline(),
    )

    classifier = get_handwriting_classifier()
    assert classifier.available() is True
    assert classifier.predict(VALID_IMAGE) == ("beta", 0.85)

    info = classifier.info()
    assert info["classifier_type"] == "hog_logreg"
    assert info["artifact"] == str(hog_artifact)
    assert info["threshold"] == pytest.approx(0.4)


def test_reset_clears_injected_classifier_and_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(handwriting_classifier, "CONFIG", {"enabled": False})
    injected = HandwritingClassifier(
        FakePipeline(),
        config={"enabled": True, "min_score": 0.5},
    )
    set_handwriting_classifier(injected)
    assert get_handwriting_classifier() is injected

    reset_handwriting_classifier()
    fresh = get_handwriting_classifier()
    assert fresh is not injected
    assert fresh.available() is False


def test_partial_injected_backend_is_wrapped_with_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        handwriting_classifier, "CONFIG", {"enabled": True, "min_score": 0.5}
    )
    backend = FakePipeline()
    set_handwriting_classifier(backend)

    classifier = get_handwriting_classifier()
    assert isinstance(classifier, HandwritingClassifier)
    assert classifier is not backend
    assert classifier.available() is True
    assert classifier.predict(VALID_IMAGE) == ("beta", 0.85)

    info = classifier.info()
    assert info["available"] is True
    assert info["threshold"] == pytest.approx(0.5)


def test_handwriting_ocr_engine_uses_adapter_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(settings.handwriting, "enabled", True)
    set_handwriting_classifier(
        HandwritingClassifier(
            FakePipeline(),
            config={"enabled": True, "min_score": 0.5},
        )
    )
    image = np.full((72, 220), 255, dtype=np.uint8)
    cv2.putText(image, "alpha", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)

    result = extract_text(image, "handwriting")
    assert result.engine == "handwriting"
    assert "beta" in result.text
    assert result.text.startswith(settings.handwriting["candidate_prefix"])
