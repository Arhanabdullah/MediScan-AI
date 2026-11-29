"""Lightweight word-crop segmentation for handwritten prescription lines."""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from app.config import settings


class WordCrop(NamedTuple):
    """A detected word crop with its position in the source image."""

    image: np.ndarray
    x: int
    y: int
    width: int
    height: int


def segment_words(image: np.ndarray, config: dict | None = None) -> list[WordCrop]:
    """Split a grayscale/colour prescription image into candidate word crops.

    Letters inside a handwritten word are joined with a horizontal dilation,
    then word regions are found with contours. Crops are returned in reading
    order. On noisy or empty images the whole image is returned as one crop so
    downstream classification still gets a chance to run.
    """
    cfg = dict(config or settings.handwriting.get("segmentation", {}))
    if image is None or getattr(image, "size", 0) == 0:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.ndim != 2 or gray.size == 0:
        return []

    inverted = cv2.bitwise_not(gray)
    _, binary = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    horizontal = int(cfg.get("horizontal_kernel", 12))
    vertical = int(cfg.get("vertical_kernel", 3))
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, horizontal), 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(1, vertical)))
    joined = cv2.dilate(binary, kernel_h, iterations=1)
    joined = cv2.morphologyEx(joined, cv2.MORPH_CLOSE, kernel_v, iterations=1)

    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_width = int(cfg.get("min_word_width", 18))
    min_height = int(cfg.get("min_word_height", 18))
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if width >= min_width and height >= min_height and width < gray.shape[1] and height < gray.shape[0]:
            boxes.append((x, y, width, height))

    boxes.sort(key=lambda box: (box[1], box[0]))
    max_words = int(cfg.get("max_words", 12))
    crops: list[WordCrop] = []
    for x, y, width, height in boxes[:max_words]:
        pad = 4
        left, right = max(0, x - pad), min(gray.shape[1], x + width + pad)
        top, bottom = max(0, y - pad), min(gray.shape[0], y + height + pad)
        crop = cv2.copyMakeBorder(
            gray[top:bottom, left:right], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
        )
        crops.append(WordCrop(crop, x, y, width, height))

    if not crops:
        crops.append(WordCrop(gray.copy(), 0, 0, gray.shape[1], gray.shape[0]))
    return crops
