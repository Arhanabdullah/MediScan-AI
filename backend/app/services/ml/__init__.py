"""Optional trained-model inference with lazy artifact loading."""

from __future__ import annotations

from .handwriting_classifier import (
    HandwritingClassifier,
    HandwritingMedicineClassifier,
    get_handwriting_classifier,
    load_handwriting_artifact,
    reset_handwriting_classifier,
    resolve_classifier_settings,
    set_handwriting_classifier,
)
from .cnn_rnn_ctc import (
    DEFAULT_CHARSET as CNN_RNN_CTC_DEFAULT_CHARSET,
    build_charset,
    build_cnn_rnn_ctc_model,
    tensorflow_available,
)
from .handwriting_cnn import (
    TorchHandwritingClassifier,
    load_torch_classifier,
    torch_available,
)
from .medicine_corrector import (
    MedicineCorrector,
    get_medicine_corrector,
    reset_medicine_corrector,
    set_medicine_corrector,
)
from .status import get_trained_model_info

__all__ = [
    "CNN_RNN_CTC_DEFAULT_CHARSET",
    "HandwritingClassifier",
    "HandwritingMedicineClassifier",
    "MedicineCorrector",
    "TorchHandwritingClassifier",
    "build_charset",
    "build_cnn_rnn_ctc_model",
    "get_handwriting_classifier",
    "get_medicine_corrector",
    "get_trained_model_info",
    "load_handwriting_artifact",
    "load_torch_classifier",
    "reset_handwriting_classifier",
    "reset_medicine_corrector",
    "resolve_classifier_settings",
    "set_handwriting_classifier",
    "set_medicine_corrector",
    "tensorflow_available",
    "torch_available",
]
