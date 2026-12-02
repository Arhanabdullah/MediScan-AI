"""Lazy inference for the handwriting medicine word classifier.

Two interchangeable backends are supported:

* ``hog_logreg`` - the existing sklearn joblib pipeline (default, lightweight).
* ``torchvision_cnn`` - an optional transfer-learning checkpoint (``.pt``).

Both expose ``predict_proba``/``classes_`` so the OCR engine, evaluation script
and tests keep the same call contract.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import BACKEND_DIR, settings
from app.services.logging import get_logger
from app.services.ml.handwriting_cnn import load_torch_classifier

logger = get_logger("ml")

CONFIG: dict[str, Any] = settings.handwriting
_lock = threading.Lock()
_instance: HandwritingMedicineClassifier | None = None  # type: ignore[name-defined]
_injected: Any | None = None


def _resolve_path(value: str | Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else BACKEND_DIR / path


def resolve_classifier_settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge the nested ``classifier`` block with legacy top-level keys."""
    source = dict(config or CONFIG)
    classifier = dict(source.get("classifier") or {})
    classifier_type = str(classifier.get("type", "hog_logreg")).lower()
    if classifier_type in {"torch", "cnn", "torchvision"}:
        classifier_type = "torchvision_cnn"
    if classifier_type not in {"hog_logreg", "torchvision_cnn"}:
        classifier_type = "hog_logreg"

    torch_config = dict(classifier.get("torch") or {})
    hog_artifact = str(
        classifier.get(
            "artifact",
            source.get("artifact", "data/models/handwriting_medicine.joblib"),
        )
    )
    hog_metadata = str(
        classifier.get(
            "metadata",
            source.get("metadata", "data/models/handwriting_medicine.json"),
        )
    )
    if classifier_type == "torchvision_cnn":
        artifact = str(
            torch_config.get("artifact", "data/models/handwriting_cnn.pt")
        )
        metadata = str(
            torch_config.get("metadata", "data/models/handwriting_cnn.json")
        )
    else:
        artifact = hog_artifact
        metadata = hog_metadata

    return {
        "type": classifier_type,
        "artifact": artifact,
        "metadata": metadata,
        "hog_artifact": hog_artifact,
        "hog_metadata": hog_metadata,
        "min_score": float(
            classifier.get("min_score", source.get("min_score", 0.55))
        ),
        "fallback_to_hog": bool(classifier.get("fallback_to_hog", True)),
        "torch": torch_config,
    }


def _load_metadata(
    classifier_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    active = classifier_settings or resolve_classifier_settings()
    path = _resolve_path(active["metadata"])
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


class HandwritingMedicineClassifier:
    """Thin wrapper around a persisted sklearn or torch handwriting pipeline."""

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
        classifier_settings = resolve_classifier_settings(self.config)
        is_cnn = classifier_settings["type"] == "torchvision_cnn"
        runtime = self.pipeline
        device = getattr(runtime, "device", None) if is_cnn else None
        return {
            "name": self.metadata.get("name", "handwriting-medicine"),
            "version": self.metadata.get("version", "untrained"),
            "enabled": bool(self.config.get("enabled", False)),
            "available": self.available(),
            "method": self.metadata.get("method", "not trained"),
            "classifier_type": classifier_settings["type"],
            "architecture": (
                (
                    self.metadata.get("architecture")
                    or classifier_settings["torch"].get("arch")
                )
                if is_cnn
                else None
            ),
            "artifact": classifier_settings["artifact"],
            "device": device,
            "metrics": self.metadata.get("metrics", {}),
            "note": self.metadata.get(
                "note", "No trained handwriting medicine classifier artifact is loaded."
            ),
        }


def _load_joblib(artifact_path: Path) -> Any | None:
    if importlib.util.find_spec("sklearn") is None or importlib.util.find_spec("joblib") is None:
        logger.warning(
            "handwriting_classifier_unavailable",
            extra={"output_summary": "sklearn/joblib missing"},
        )
        return None
    if not artifact_path.is_file():
        return None
    try:
        import joblib

        payload = joblib.load(artifact_path)
        return payload.get("pipeline") if isinstance(payload, dict) else payload
    except Exception as error:
        logger.warning(
            "handwriting_classifier_load_failed", extra={"output_summary": str(error)}
        )
        return None


def load_handwriting_artifact(
    artifact_path: str | Path,
    config: dict[str, Any] | None = None,
) -> Any | None:
    """Load a ``.joblib`` HOG pipeline or a ``.pt`` transfer-learning checkpoint."""
    path = _resolve_path(artifact_path)
    if path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
        return load_torch_classifier(path, config)
    return _load_joblib(path)


def _hog_settings(classifier_settings: dict[str, Any]) -> dict[str, Any]:
    """Effective settings when the HOG joblib pipeline is the active backend."""
    return {
        **classifier_settings,
        "type": "hog_logreg",
        "artifact": classifier_settings["hog_artifact"],
        "metadata": classifier_settings["hog_metadata"],
    }


def _load_pipeline() -> tuple[Any | None, dict[str, Any]]:
    """Load the configured backend and report the settings actually in use."""
    classifier_settings = resolve_classifier_settings()
    if not CONFIG.get("enabled", False):
        return None, classifier_settings

    if classifier_settings["type"] == "torchvision_cnn":
        candidate = load_handwriting_artifact(
            classifier_settings["artifact"], classifier_settings["torch"]
        )
        if candidate is not None:
            return candidate, classifier_settings
        if not classifier_settings.get("fallback_to_hog", True):
            return None, classifier_settings
        logger.warning(
            "handwriting_cnn_fallback",
            extra={"output_summary": "torchvision checkpoint unavailable; using HOG artifact"},
        )

    # HOG path, or safe fallback when the requested CNN cannot be loaded.
    hog_settings = _hog_settings(classifier_settings)
    return _load_joblib(_resolve_path(hog_settings["artifact"])), hog_settings


def get_handwriting_classifier() -> HandwritingMedicineClassifier:
    global _instance
    with _lock:
        if _instance is None:
            if _injected is not None:
                candidate, classifier_settings = _injected, resolve_classifier_settings()
            else:
                candidate, classifier_settings = _load_pipeline()
            if candidate is not None and hasattr(candidate, "predict") and hasattr(candidate, "available"):
                # A full classifier (e.g. an injected test double).
                _instance = candidate
            else:
                runtime = {
                    **CONFIG,
                    "min_score": classifier_settings["min_score"],
                    "artifact": classifier_settings["artifact"],
                    "metadata": classifier_settings["metadata"],
                    "classifier": {
                        **dict(CONFIG.get("classifier") or {}),
                        **classifier_settings,
                    },
                }
                _instance = HandwritingMedicineClassifier(
                    candidate, _load_metadata(classifier_settings), runtime
                )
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
