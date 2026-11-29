"""Optional trained-model inference with lazy artifact loading."""

from __future__ import annotations

from .handwriting_classifier import (
    HandwritingMedicineClassifier,
    get_handwriting_classifier,
    reset_handwriting_classifier,
    set_handwriting_classifier,
)
from .medicine_corrector import (
    MedicineCorrector,
    get_medicine_corrector,
    reset_medicine_corrector,
    set_medicine_corrector,
)
from .status import get_trained_model_info

__all__ = [
    "HandwritingMedicineClassifier",
    "MedicineCorrector",
    "get_handwriting_classifier",
    "get_medicine_corrector",
    "get_trained_model_info",
    "reset_handwriting_classifier",
    "reset_medicine_corrector",
    "set_handwriting_classifier",
    "set_medicine_corrector",
]
