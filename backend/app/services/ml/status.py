"""Status-only view of trained models, safe for the public model-info endpoint."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from app.config import BACKEND_DIR, settings
from app.services.ml.handwriting_classifier import (
    get_handwriting_classifier,
    resolve_classifier_settings,
)
from app.services.ml.medicine_corrector import get_medicine_corrector


def _read_metadata(path: str) -> dict[str, Any]:
    target: Path = BACKEND_DIR / path
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_trained_model_info() -> dict[str, Any]:
    corrector_config = settings.model["medicine_corrector"]
    ner_config = settings.model["ner"]
    handwriting_config = settings.handwriting

    try:
        spacy_installed = importlib.util.find_spec("spacy") is not None
    except (ImportError, ValueError):
        spacy_installed = False

    ner_model_path: Path = BACKEND_DIR / str(ner_config.get("model_path", ""))
    ner_metadata = _read_metadata(str(ner_config.get("metadata", "")))

    corrector = get_medicine_corrector()
    corrector_info = corrector.info()
    handwriting_info = get_handwriting_classifier().info()
    ner_available = bool(
        ner_config.get("enabled") and spacy_installed and ner_model_path.exists()
    )

    # Imported lazily to avoid a module cycle through the OCR registry.
    from app.services.ocr.vision_llm import get_vision_llm_status

    vision_status = get_vision_llm_status()
    # ``trained_model`` describes locally trained artifacts; the external vision
    # LLM is reported separately and does not imply a trained local model.
    trained = bool(
        corrector_info["available"]
        or ner_available
        or handwriting_info["available"]
    )
    handwriting_settings = resolve_classifier_settings(handwriting_config)
    handwriting_artifact = BACKEND_DIR / str(handwriting_settings["artifact"])
    hog_artifact = BACKEND_DIR / str(handwriting_settings["hog_artifact"])
    artifacts_present = bool(
        (BACKEND_DIR / str(corrector_config.get("artifact", ""))).is_file()
        or ner_model_path.exists()
        or handwriting_artifact.is_file()
        or (
            handwriting_settings.get("fallback_to_hog", True)
            and hog_artifact.is_file()
        )
    )

    return {
        "trained_model": trained,
        "artifacts_present": artifacts_present,
        "models": {
            "handwriting_medicine": handwriting_info,
            "medicine_corrector": corrector_info,
            "ner": {
                "name": ner_metadata.get("name", "prescription-ner"),
                "version": ner_metadata.get("version", "untrained"),
                "enabled": bool(ner_config.get("enabled", False)),
                "available": ner_available,
                "method": ner_metadata.get("method", "not trained"),
                "metrics": ner_metadata.get("metrics", {}),
                "note": ner_metadata.get("note", "No trained NER artifact is loaded."),
            },
            "vision_llm": vision_status,
        },
    }
