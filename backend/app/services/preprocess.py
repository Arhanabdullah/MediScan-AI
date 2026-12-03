"""OpenCV image preprocessing pipeline."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np

from app.config import settings
from app.services.logging import log_stage
from app.services.protocols import PreprocessResult

VALID_MODES = ("original", "threshold", "enhanced", "handwriting")
ORIGINAL_MAX_DIMENSION = 2000


def preprocess_image(data: bytes, mode: str = "threshold") -> PreprocessResult:
    """Decode, scale and enhance an uploaded image.

    ``original`` keeps the uploaded colour image for vision-language models,
    resizing only when the long side exceeds ``ORIGINAL_MAX_DIMENSION``.
    ``threshold`` produces the binary image Tesseract expects; ``enhanced``
    keeps the CLAHE grayscale image that deep-learning OCR engines prefer.
    ``handwriting`` preserves denoised CLAHE grayscale strokes without the
    morphological closing that would merge handwritten words together.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown preprocessing mode: {mode}")

    image_hash = hashlib.blake2b(data, digest_size=8).hexdigest()
    with log_stage("preprocess", mode=mode, input_hash=image_hash):
        image_array = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError("Unable to decode image. Upload a valid PNG, JPEG, or WEBP image.")

        height, width = image.shape[:2]
        warnings: list[str] = []
        max_dimension = (
            ORIGINAL_MAX_DIMENSION
            if mode == "original"
            else settings.max_image_dimension
        )
        scale = min(1.0, max_dimension / max(height, width))

        if scale < 1.0:
            processed_width = int(width * scale)
            processed_height = int(height * scale)
            image = cv2.resize(image, (processed_width, processed_height), interpolation=cv2.INTER_AREA)
            warnings.append("Image was resized for processing.")
        else:
            processed_width = width
            processed_height = height

        if mode == "original":
            processed = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            contrast = clahe.apply(denoised)

            if mode in ("enhanced", "handwriting"):
                processed = contrast
            else:
                processed = cv2.adaptiveThreshold(
                    contrast,
                    255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY,
                    31,
                    11,
                )
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)

        size = {
            "width": int(width),
            "height": int(height),
            "processed_width": int(processed_width),
            "processed_height": int(processed_height),
        }
        return PreprocessResult(processed, size, warnings)
