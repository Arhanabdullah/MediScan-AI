"""Lazy inference for the handwriting medicine word classifier.

Two interchangeable backends are supported:

* ``hog_logreg`` - the existing sklearn joblib pipeline (default, lightweight).
* ``torchvision_cnn`` - an optional transfer-learning checkpoint (``.pt``).

Both expose ``predict_proba``/``classes_`` so the OCR engine, evaluation script
and tests keep the same call contract. ``HandwritingClassifier`` is the stable
adapter used by the OCR engine: it loads its backend lazily, maps probability
indices to checkpoint labels and applies the configured confidence threshold.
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
_instance: HandwritingClassifier | None = None  # type: ignore[name-defined]
_injected: Any | None = None

_DEFAULT_MIN_SCORE = 0.70
_DEFAULT_MIN_MARGIN = 0.25
_BACKGROUND_LABEL = "__background__"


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

    hog_min_score = float(
        classifier.get("min_score", source.get("min_score", _DEFAULT_MIN_SCORE))
    )
    try:
        min_margin = float(
            classifier.get("min_margin", source.get("min_margin", _DEFAULT_MIN_MARGIN))
        )
    except (TypeError, ValueError):
        min_margin = _DEFAULT_MIN_MARGIN
    default_min_score = hog_min_score
    if classifier_type == "torchvision_cnn" and "min_score" in torch_config:
        default_min_score = torch_config["min_score"]

    return {
        "type": classifier_type,
        "artifact": artifact,
        "metadata": metadata,
        "hog_artifact": hog_artifact,
        "hog_metadata": hog_metadata,
        "min_score": float(default_min_score),
        "min_margin": min_margin,
        "hog_min_score": hog_min_score,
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


def _is_valid_image(image: Any) -> bool:
    """Accept a non-empty grayscale, BGR or BGRA OpenCV image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        return False
    if image.ndim == 2:
        return True
    return image.ndim == 3 and image.shape[2] in {1, 3, 4}


class HandwritingClassifier:
    """Stable OCR-facing adapter around a persisted handwriting pipeline.

    The backend can be supplied directly (tests/custom deployments) or loaded
    lazily through ``loader`` (the normal application path). ``loader`` returns
    either a pipeline or ``(pipeline, effective_settings)`` so fallback decisions
    such as CNN -> HOG are reflected in :meth:`info`.
    """

    def __init__(
        self,
        pipeline: Any | None = None,
        metadata: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        loader: Any | None = None,
        metadata_loader: Any | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.metadata = dict(metadata or {})
        self.config = dict(CONFIG if config is None else config)
        self._loader = loader
        self._metadata_loader = metadata_loader
        self._loaded = pipeline is not None or loader is None
        self._effective_settings: dict[str, Any] | None = None
        self._load_lock = threading.RLock()

    def _ensure_pipeline(self) -> Any | None:
        if self._loaded:
            return self.pipeline
        with self._load_lock:
            if self._loaded:
                return self.pipeline
            # Mark as attempted before loading so a persistent failure is not
            # retried on every crop. reset_handwriting_classifier() clears it.
            self._loaded = True
            try:
                loaded = self._loader() if self._loader is not None else None
            except Exception as error:
                logger.warning(
                    "handwriting_classifier_load_failed",
                    extra={"output_summary": str(error)},
                )
                return None

            settings_payload: dict[str, Any] | None = None
            if isinstance(loaded, tuple) and len(loaded) == 2:
                candidate, settings_payload = loaded
            else:
                candidate = loaded

            self.pipeline = candidate
            if isinstance(settings_payload, dict):
                self._effective_settings = dict(settings_payload)
                if "min_score" in settings_payload:
                    try:
                        self.config["min_score"] = float(settings_payload["min_score"])
                    except (TypeError, ValueError):
                        pass
                if "min_margin" in settings_payload:
                    try:
                        self.config["min_margin"] = float(settings_payload["min_margin"])
                    except (TypeError, ValueError):
                        pass
                if self._metadata_loader is not None:
                    try:
                        metadata = self._metadata_loader(settings_payload)
                    except Exception as error:
                        logger.warning(
                            "handwriting_metadata_load_failed",
                            extra={"output_summary": str(error)},
                        )
                    else:
                        if metadata:
                            self.metadata = dict(metadata)
            return self.pipeline

    def available(self) -> bool:
        pipeline = self._ensure_pipeline()
        return (
            pipeline is not None
            and callable(getattr(pipeline, "predict_proba", None))
            and hasattr(pipeline, "classes_")
        )

    def predict(self, image: np.ndarray) -> tuple[str, float] | None:
        """Return ``(label, probability)`` when confident, otherwise ``None``."""
        if not _is_valid_image(image):
            return None
        pipeline = self._ensure_pipeline()
        if pipeline is None or not callable(getattr(pipeline, "predict_proba", None)):
            return None
        try:
            classes = np.asarray(getattr(pipeline, "classes_", []))
            probabilities = np.asarray(pipeline.predict_proba([image]))
            if probabilities.ndim == 0:
                raise ValueError("predict_proba returned a scalar")
            row = probabilities[0] if probabilities.ndim > 1 else probabilities
            if row.size == 0 or classes.size == 0:
                raise ValueError("classifier returned no probabilities or classes")
            if row.size != classes.size:
                raise ValueError(
                    f"predict_proba returned {row.size} scores for {classes.size} classes"
                )
            index = int(row.argmax())
            score = float(row[index])
            if not np.isfinite(row).all():
                raise ValueError("predict_proba returned a non-finite score")
            threshold_value = self.config.get("min_score")
            margin_value = self.config.get("min_margin")
            if threshold_value is None or margin_value is None:
                resolved = resolve_classifier_settings(self.config)
                if threshold_value is None:
                    threshold_value = resolved["min_score"]
                if margin_value is None:
                    margin_value = resolved["min_margin"]
            threshold = float(threshold_value)
            min_margin = float(margin_value)
            ordered = np.sort(row)[::-1]
            runner_up = float(ordered[1]) if ordered.size > 1 else 0.0
            if score < threshold or (score - runner_up) < min_margin:
                return None
            label = str(classes[index])
            if label == _BACKGROUND_LABEL:
                return None
        except Exception as error:
            logger.warning(
                "handwriting_classifier_failed",
                extra={"output_summary": str(error)},
            )
            return None
        return label, round(score, 3)

    def info(self) -> dict[str, Any]:
        pipeline = self._ensure_pipeline()
        classifier_settings = self._effective_settings or resolve_classifier_settings(
            self.config
        )
        classifier_settings.setdefault("min_margin", _DEFAULT_MIN_MARGIN)
        is_cnn = classifier_settings["type"] == "torchvision_cnn"
        device = getattr(pipeline, "device", None) if is_cnn and pipeline is not None else None
        image_size = (
            getattr(pipeline, "image_size", None)
            if is_cnn and pipeline is not None
            else None
        )
        return {
            "name": self.metadata.get("name", "handwriting-medicine"),
            "version": self.metadata.get("version", "untrained"),
            "enabled": bool(self.config.get("enabled", False)),
            "available": bool(
                pipeline is not None
                and callable(getattr(pipeline, "predict_proba", None))
                and hasattr(pipeline, "classes_")
            ),
            "method": self.metadata.get("method", "not trained"),
            "classifier_type": classifier_settings["type"],
            "architecture": (
                (
                    self.metadata.get("architecture")
                    or dict(classifier_settings.get("torch") or {}).get("arch")
                )
                if is_cnn
                else None
            ),
            "artifact": classifier_settings["artifact"],
            "device": device,
            "image_size": image_size,
            "threshold": self.config.get("min_score", classifier_settings["min_score"]),
            "min_margin": self.config.get("min_margin", classifier_settings["min_margin"]),
            "metrics": self.metadata.get("metrics", {}),
            "note": self.metadata.get(
                "note", "No trained handwriting medicine classifier artifact is loaded."
            ),
        }


# Backwards-compatible name used by earlier phases and external scripts.
HandwritingMedicineClassifier = HandwritingClassifier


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
        "min_score": classifier_settings.get(
            "hog_min_score", classifier_settings["min_score"]
        ),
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


def _is_full_classifier(candidate: Any) -> bool:
    return all(
        callable(getattr(candidate, method, None))
        for method in ("available", "predict", "info")
    )


def get_handwriting_classifier() -> HandwritingClassifier:
    global _instance
    with _lock:
        if _instance is None:
            if _injected is not None:
                if _is_full_classifier(_injected):
                    _instance = _injected
                else:
                    classifier_settings = resolve_classifier_settings()
                    runtime = {
                        **CONFIG,
                        "min_score": classifier_settings["min_score"],
                        "min_margin": classifier_settings["min_margin"],
                    }
                    _instance = HandwritingClassifier(
                        _injected,
                        _load_metadata(classifier_settings),
                        runtime,
                    )
            else:
                _instance = HandwritingClassifier(
                    metadata={},
                    config=dict(CONFIG),
                    loader=_load_pipeline,
                    metadata_loader=_load_metadata,
                )
        return _instance


def set_handwriting_classifier(classifier: Any | None) -> None:
    """Inject a classifier or backend pipeline for tests/custom deployments."""
    global _instance, _injected
    with _lock:
        _injected = classifier
        _instance = None


def reset_handwriting_classifier() -> None:
    """Clear both cached and injected inference state after config changes."""
    global _instance, _injected
    with _lock:
        _instance = None
        _injected = None
