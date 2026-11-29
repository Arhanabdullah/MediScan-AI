"""Optional handwriting OCR engine backed by a trained word classifier.

It does not attempt full handwriting text recognition. It segments word crops
and emits each confident prediction as a medicine candidate. The existing
NLP/confidence/matching stages then map that text to the medicine catalogue.
"""

from __future__ import annotations

import numpy as np

from app.config import settings
from app.services.handwriting import segment_words
from app.services.ml import get_handwriting_classifier

from .base import BaseOCREngine


class HandwritingEngine(BaseOCREngine):
    name = "handwriting"
    display_name = "Handwriting medicine classifier"
    preferred_preprocess = "handwriting"

    def __init__(self, **options: object) -> None:
        super().__init__(**options)
        self.config = settings.handwriting

    def available(self) -> bool:
        return bool(self.config.get("enabled", False)) and bool(
            get_handwriting_classifier().available()
        )

    def _extract(self, image: np.ndarray) -> str:
        classifier = get_handwriting_classifier()
        if not classifier.available():
            return ""
        names: list[str] = []
        prefix = str(self.config.get("candidate_prefix", ""))
        for crop in segment_words(image, self.config.get("segmentation")):
            prediction = classifier.predict(crop.image)
            if prediction:
                names.append(f"{prefix}{prediction[0]}")
        # One medicine may be split into several crops; keep order and dedupe.
        return "\n".join(dict.fromkeys(names))
