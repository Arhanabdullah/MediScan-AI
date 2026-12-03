"""Tests for optional CNN and vision-LLM integrations.

PyTorch is not required in the default CI install, so these tests exercise the
safe configuration/dispatch paths, the missing-optional-dependency fallback and
a mocked vision-LLM response.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ml import (
    load_handwriting_artifact,
    resolve_classifier_settings,
    torch_available,
)
from app.services.ocr import OCRRegistry, VisionLLMEngine, extract_text
from app.services.ocr.vision_llm import (
    MAX_PROVIDER_IMAGE_DIMENSION,
    get_vision_llm_status,
    parse_vision_response,
)


def test_classifier_settings_can_select_cnn_checkpoint() -> None:
    settings = resolve_classifier_settings(
        {
            "enabled": True,
            "classifier": {
                "type": "torchvision_cnn",
                "min_score": 0.42,
                "torch": {
                    "arch": "efficientnet_b0",
                    "artifact": "data/models/custom.pt",
                    "metadata": "data/models/custom.json",
                },
            },
        }
    )
    assert settings["type"] == "torchvision_cnn"
    assert settings["artifact"] == "data/models/custom.pt"
    assert settings["metadata"] == "data/models/custom.json"
    assert settings["min_score"] == pytest.approx(0.42)
    assert settings["torch"]["arch"] == "efficientnet_b0"


def test_missing_torch_checkpoint_fails_safe(tmp_path: Path) -> None:
    if torch_available():
        pytest.skip("torch is installed; the missing-dependency path is not active")
    artifact = tmp_path / "handwriting.pt"
    artifact.write_bytes(b"not-a-real-checkpoint")
    assert load_handwriting_artifact(artifact) is None


def test_cnn_request_falls_back_to_hog_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.services.ml import handwriting_classifier

    monkeypatch.setattr(
        handwriting_classifier,
        "CONFIG",
        {
            "enabled": True,
            "classifier": {
                "type": "torchvision_cnn",
                "artifact": str(tmp_path / "hog.joblib"),
                "metadata": str(tmp_path / "hog.json"),
                "fallback_to_hog": True,
                "torch": {
                    "arch": "resnet18",
                    "artifact": str(tmp_path / "missing.pt"),
                    "metadata": str(tmp_path / "missing.json"),
                },
            },
        },
    )
    pipeline, effective = handwriting_classifier._load_pipeline()
    assert pipeline is None  # neither artifact exists; the path still fails safe
    assert effective["type"] == "hog_logreg"
    assert effective["artifact"] == str(tmp_path / "hog.joblib")
    assert effective["metadata"] == str(tmp_path / "hog.json")


def test_create_model_loads_pretrained_backbone_then_swaps_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pretrained builders reject num_classes != 1000, so the head is swapped later."""
    torch = pytest.importorskip("torch")
    from app.services.ml import handwriting_cnn

    captured: dict[str, object] = {}

    class DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(8, 1000)

    class FakeModels:
        @staticmethod
        def get_model_weights(arch: str) -> object:
            return type("Weights", (), {"DEFAULT": f"{arch}-weights"})

        @staticmethod
        def resnet18(**kwargs: object) -> DummyModel:
            captured.update(kwargs)
            return DummyModel()

    monkeypatch.setattr(handwriting_cnn, "_import_torch", lambda: (torch, FakeModels))
    model = handwriting_cnn.create_model("resnet18", 42, pretrained=True)

    assert captured["weights"] == "resnet18-weights"
    assert "num_classes" not in captured
    assert model.fc.out_features == 42


@pytest.mark.parametrize(
    "arch",
    [
        "resnet18",
        "resnet34",
        "resnet50",
        "mobilenet_v3_small",
        "mobilenet_v3_large",
        "efficientnet_b0",
    ],
)
def test_create_model_supports_each_architecture(arch: str) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from app.services.ml.handwriting_cnn import create_model, get_classifier_head

    model = create_model(arch, 42, pretrained=False)
    assert get_classifier_head(model).out_features == 42


def test_vision_llm_engine_is_registered_and_fails_safe_when_disabled() -> None:
    assert "vision_llm" in OCRRegistry.names()
    result = extract_text(np.zeros((40, 40), dtype=np.uint8), "vision_llm")
    assert result.engine == "vision_llm-unavailable"
    assert result.text == ""


def test_vision_llm_requires_api_key_for_hosted_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VISION_LLM_TEST_KEY", raising=False)
    engine = VisionLLMEngine(
        enabled=True,
        provider="openai_compatible",
        model="test-model",
        api_base="https://example.invalid/v1",
        api_key_env="VISION_LLM_TEST_KEY",
    )
    assert engine.available() is False


def test_vision_llm_ollama_does_not_require_api_key() -> None:
    engine = VisionLLMEngine(
        enabled=True,
        provider="ollama",
        model="qwen2.5-vl",
        api_base="http://localhost:11434",
    )
    assert engine.available() is True


def test_vision_llm_returns_structured_transcription_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VISION_LLM_TEST_KEY", "secret-not-logged")
    engine = VisionLLMEngine(
        enabled=True,
        provider="openai_compatible",
        model="test-model",
        api_base="https://example.invalid/v1",
        api_key_env="VISION_LLM_TEST_KEY",
    )
    response = {
        "medicines": [
            {
                "text": "Paracetamol",
                "strength": "500 mg",
                "form": "tablet",
                "frequency": "twice daily",
                "legible": True,
            }
        ]
    }
    monkeypatch.setattr(
        engine,
        "_extract_openai",
        lambda encoded, prompt: f"```json\n{json.dumps(response)}\n```",
    )
    image = np.full((40, 80), 255, dtype=np.uint8)
    result = engine.extract(image)
    assert result.engine == "vision_llm"
    assert result.text == "Paracetamol 500 mg tablet twice daily"
    assert result.warnings == []


def test_vision_llm_uses_original_preprocess_and_caps_long_side() -> None:
    engine = VisionLLMEngine()
    assert engine.preferred_preprocess == "original"

    image = np.zeros((100, MAX_PROVIDER_IMAGE_DIMENSION + 400, 3), dtype=np.uint8)
    prepared = engine._prepare_image(image)
    assert prepared.ndim == 3
    assert max(prepared.shape[:2]) == MAX_PROVIDER_IMAGE_DIMENSION
    assert prepared.shape[1] > prepared.shape[0]


def test_vision_llm_drops_illegible_entries_and_unclear_tokens() -> None:
    response = {
        "medicines": [
            {
                "text": "Paracetamol 500 mg",
                "strength": "500 mg",
                "form": "tablet",
                "frequency": "twice daily",
                "legible": True,
            },
            {
                "text": "[unclear]",
                "strength": None,
                "form": None,
                "frequency": None,
                "legible": True,
            },
            {
                "text": "Amoxicillin",
                "strength": "500 mg",
                "form": "capsule",
                "frequency": "three times daily",
                "legible": False,
            },
            {
                "text": "Cetirizine [unclear]",
                "strength": "10 mg",
                "form": "tablet",
                "frequency": "at bedtime",
                "legible": True,
            },
        ]
    }

    text = parse_vision_response(
        "The prescription contains:\n"
        + json.dumps(response)
        + "\nEnd of response."
    )

    assert text == (
        "Paracetamol 500 mg tablet twice daily\n"
        "Cetirizine 10 mg tablet at bedtime"
    )
    assert "Amoxicillin" not in text
    assert "unclear" not in text.casefold()
    assert "None" not in text


def test_vision_llm_rejects_malformed_json() -> None:
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_vision_response("Paracetamol 500 mg tablet twice daily")


def test_vision_llm_status_never_exposes_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VISION_LLM_API_KEY", "secret-not-logged")
    status = get_vision_llm_status()
    serialised = json.dumps(status)
    assert "secret-not-logged" not in serialised
    assert "vision-llm-ocr" == status["name"]
