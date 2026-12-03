"""Deterministic synthetic OCR fallback used for development and tests."""

from __future__ import annotations

import os

import numpy as np

from app.config import settings
from app.services.protocols import OCRResult

from .base import BaseOCREngine


def demo_mode_enabled() -> bool:
    """Only expose deterministic demo OCR in tests or explicit demo mode."""
    env = os.getenv("ENV", "").strip().lower()
    demo_mode = os.getenv("DEMO_MODE", "").strip().lower()
    return env == "test" or demo_mode in {"1", "true", "yes", "on"}


class DemoEngine(BaseOCREngine):
    name = "demo-fallback"
    display_name = "Demo OCR"
    preferred_preprocess = "threshold"

    def available(self) -> bool:
        return demo_mode_enabled()

    def extract(self, image: np.ndarray) -> OCRResult:
        if not self.available():
            return OCRResult("", "ocr-unavailable", ["No OCR engine available"])
        return super().extract(image)

    def _extract(self, image: np.ndarray) -> str:
        return settings.demo_text
