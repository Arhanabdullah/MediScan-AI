"""Optional CNN-RNN-CTC OCR engine (TensorFlow, imported lazily).

Full-image text OCR using the model reimplemented in
``app.services.ml.cnn_rnn_ctc`` (a faithful port of the
mesolitica/NLP-Models-Tensorflow ``ocr/1.cnn-rnn-ctc.ipynb`` notebook:
CNN front-end + 2-layer LSTM + CTC). Unlike the typed-OCR engines it is a
*trainable* model: enable it, point ``model_path`` at a locally trained
artifact produced by ``scripts/train_cnn_rnn_ctc.py``, install the optional
TensorFlow requirements (``requirements-ocr-tf.txt``) and set
``OCR_BACKEND=cnn_rnn_ctc``. It stays off by default and fails safe:
unavailable when TensorFlow is missing, the artifact is missing, or loading
fails. No images leave the machine; nothing is logged but engine status.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import BACKEND_DIR
from app.services.logging import get_logger
from app.services.ml.cnn_rnn_ctc import (
    BLANK_INDEX,
    DEFAULT_BEAM_WIDTH,
    DEFAULT_CHARSET,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_STEPSIZE,
    NUM_HIDDEN,
    build_charset,
    ctc_decode,
    prepare_image,
    tensorflow_available,
)

from .base import BaseOCREngine

logger = get_logger("ocr")

_KERAS_FILE = "model.keras"
_SAVED_MODEL_FILE = "saved_model.pb"
_LEGACY_H5_FILE = "model.h5"
_CHARSET_FILE = "charset.json"
_METADATA_FILE = "metadata.json"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


class CNNRNNCTCEngine(BaseOCREngine):
    """CNN + 2xLSTM + CTC full-image OCR with a locally trained artifact."""

    name = "cnn_rnn_ctc"
    display_name = "CNN-RNN-CTC"
    preferred_preprocess = "enhanced"

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.enabled = bool(options.get("enabled", False))
        self.preferred_preprocess = str(options.get("preferred_preprocess", self.preferred_preprocess))
        self.model_path = self._resolve_path(str(options.get("model_path", "data/models/cnn_rnn_ctc")))
        self.charset_override: str | None = options.get("charset") or None
        self.image_height = int(options.get("image_height", IMAGE_HEIGHT))
        self.image_width = int(options.get("image_width", IMAGE_WIDTH))
        self.max_stepsize = int(options.get("max_stepsize", MAX_STEPSIZE))
        self.num_hidden = int(options.get("num_hidden", NUM_HIDDEN))
        self.ctc_decode_method = str(options.get("ctc_decode", "beam_search")).lower()
        self.beam_width = int(options.get("beam_width", DEFAULT_BEAM_WIDTH))
        self.blank_index = int(options.get("blank_index", BLANK_INDEX))
        self._model: Any = None
        self._decode_maps: dict[int, str] = {}
        self._num_classes: int | None = None
        self._load_attempted = False
        self._load_failed = False
        self._lock = threading.Lock()

    # -- paths ---------------------------------------------------------------

    @staticmethod
    def _resolve_path(value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = BACKEND_DIR / path
        return path

    def _artifact_dir(self) -> Path:
        return self.model_path if self.model_path.is_dir() else self.model_path.parent

    def _load_target(self) -> Path | None:
        """Locate a Keras/SavedModel artifact file or directory."""
        base = self.model_path
        if base.is_file():
            return base
        if base.is_dir():
            for name in (_KERAS_FILE, _SAVED_MODEL_FILE, _LEGACY_H5_FILE):
                if (base / name).is_file():
                    return base / name if name != _SAVED_MODEL_FILE else base
            keras_files = sorted(base.glob("*.keras"))
            if keras_files:
                return keras_files[0]
            h5_files = sorted(base.glob("*.h5"))
            if h5_files:
                return h5_files[0]
        return None

    # -- charset -------------------------------------------------------------

    def _artifact_charset(self) -> str | None:
        artifact_dir = self._artifact_dir()
        for name in (_CHARSET_FILE, _METADATA_FILE):
            path = artifact_dir / name
            if not path.is_file():
                continue
            data = _read_json(path)
            charset = data.get("charset")
            if isinstance(charset, str) and charset:
                return charset
            if isinstance(charset, list) and charset:
                return "".join(str(item) for item in charset)
            encode_maps = data.get("encode_maps")
            if isinstance(encode_maps, dict) and encode_maps:
                ordered = sorted(
                    ((k, v) for k, v in encode_maps.items() if isinstance(v, int) and k != ""),
                    key=lambda item: item[1],
                )
                if ordered:
                    return "".join(item[0] for item in ordered)
        return None

    def _resolve_charset(self) -> str:
        return (
            self._artifact_charset()
            or self.charset_override
            or DEFAULT_CHARSET
        )

    # -- model loading -------------------------------------------------------

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._load_attempted and self._load_failed:
            return False
        with self._lock:
            if self._model is not None:
                return True
            if self._load_attempted and self._load_failed:
                return False
            self._load_attempted = True
            target = self._load_target()
            if target is None:
                self._load_failed = True
                return False
            try:
                from app.services.ml.cnn_rnn_ctc import _import_tensorflow

                tf = _import_tensorflow()
                model = tf.keras.models.load_model(target)
                charset = self._resolve_charset()
                _, _, decode_maps, num_classes = build_charset(charset)
                output_classes = int(model.output_shape[-1])
                if output_classes != num_classes:
                    logger.warning(
                        "cnn_rnn_ctc_num_classes_mismatch",
                        extra={
                            "output_summary": (
                                f"model outputs {output_classes} classes; "
                                f"charset implies {num_classes}"
                            )
                        },
                    )
                self._model = model
                self._decode_maps = decode_maps
                self._num_classes = output_classes
                self._load_failed = False
                return True
            except Exception as error:  # corrupt artifact / version mismatch
                logger.warning("cnn_rnn_ctc_load_failed", extra={"output_summary": str(error)})
                self._load_failed = True
                self._model = None
                return False

    # -- OCR contract --------------------------------------------------------

    def available(self) -> bool:
        if not self.enabled:
            return False
        if not tensorflow_available():
            return False
        if self._load_target() is None:
            return False
        return self._ensure_loaded()

    def _extract(self, image: np.ndarray) -> str:
        if not self.available():
            return ""
        batch = prepare_image(image, self.image_height, self.image_width)
        outputs = self._model(batch, training=False)  # type: ignore[operator]
        logits = outputs.numpy() if hasattr(outputs, "numpy") else np.asarray(outputs)
        single = np.asarray(logits[0], dtype=np.float32)  # [time, num_classes]
        return ctc_decode(
            single,
            self._decode_maps,
            blank_index=self.blank_index,
            method=self.ctc_decode_method,
            beam_width=self.beam_width,
        )
