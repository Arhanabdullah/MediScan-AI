"""Lazy inference for the synthetic handwriting medicine classifier."""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import BACKEND_DIR, settings
from app.services.logging import get_logger

logger = get_logger("ml")

CONFIG: dict[str, Any] = settings.handwriting
_lock = threading.Lock()
_instance: HandwritingMedicineClassifier | None = None  # type: ignore[name-defined]
_injected: Any | None = None


def _load_metadata() -> dict[str, Any]:
    path = BACKEND_DIR / str(CONFIG.get("metadata", "data/models/handwriting_medicine.json"))
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


class HandwritingMedicineClassifier:
    """Thin wrapper around the persisted sklearn handwriting pipeline."""

    def __init__(
        self,
        pipeline: Any | None,
        metadata: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.metadata = dict(metadata or {})
        self.config = dict(config or CONFIG)

    def available(self) -> bool:
        return self.pipeline is not None and hasattr(self.pipeline, "predict_proba")

    def predict(self, image: np.ndarray) -> tuple[str, float] | None:
        """Return (canonical medicine name, probability) when confident."""
        if not self.available() or image is None or getattr(image, "size", 0) == 0:
            return None
        try:
            probabilities = self.pipeline.predict_proba([image])[0]
            index = int(np.asarray(probabilities).argmax())
            score = float(probabilities[index])
            label = str(self.pipeline.classes_[index])
        except Exception as error:
            logger.warning("handwriting_classifier_failed", extra={"output_summary": str(error)})
            return None
        if score < float(self.config.get("min_score", 0.55)):
            return None
        return label, round(score, 3)

    def info(self) -> dict[str, Any]:
        return {
            "name": self.metadata.get("name", "handwriting-medicine"),
            "version": self.metadata.get("version", "untrained"),
            "enabled": bool(self.config.get("enabled", False)),
            "available": self.available(),
            "method": self.metadata.get("method", "not trained"),
            "metrics": self.metadata.get("metrics", {}),
            "note": self.metadata.get(
                "note", "No trained handwriting medicine classifier artifact is loaded."
            ),
        }


def _load_pipeline() -> Any | None:
    if not CONFIG.get("enabled", False):
        return None
    if importlib.util.find_spec("sklearn") is None or importlib.util.find_spec("joblib") is None:
        logger.warning("handwriting_classifier_unavailable", extra={"output_summary": "sklearn/joblib missing"})
        return None
    artifact = BACKEND_DIR / str(CONFIG.get("artifact", "data/models/handwriting_medicine.joblib"))
    if not artifact.is_file():
        return None
    try:
        import joblib

        payload = joblib.load(artifact)
        return payload.get("pipeline") if isinstance(payload, dict) else payload
    except Exception as error:
        logger.warning("handwriting_classifier_load_failed", extra={"output_summary": str(error)})
        return None


def get_handwriting_classifier() -> HandwritingMedicineClassifier:
    global _instance
    with _lock:
        if _instance is None:
            candidate = _injected if _injected is not None else _load_pipeline()
            if candidate is not None and hasattr(candidate, "predict") and hasattr(candidate, "available"):
                # A full classifier (e.g. an injected test double).
                _instance = candidate
            else:
                _instance = HandwritingMedicineClassifier(candidate, _load_metadata())
        return _instance


def set_handwriting_classifier(classifier: Any | None) -> None:
    """Inject a classifier for tests/custom deployments."""
    global _instance, _injected
    with _lock:
        _injected = classifier
        _instance = None


def reset_handwriting_classifier() -> None:
    """Clear cached inference state after training or config changes."""
    global _instance
    with _lock:
        _instance = None
