"""HOG feature extractor for handwriting word crops.

Implemented with OpenCV/NumPy so training and inference work without skimage.
The transformer is part of the persisted sklearn pipeline, therefore inference
only needs a grayscale crop, not a separately preprocessed feature vector.
"""

from __future__ import annotations

from typing import Any, Iterable

import cv2
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def hog_features(
    image: np.ndarray,
    image_size: int = 64,
    cell_size: int = 8,
    orientations: int = 9,
) -> np.ndarray:
    """Return a normalised HOG descriptor for one grayscale image."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    gray = resized.astype(np.float32) / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = np.mod(angle, 180.0)

    bins = int(image_size // cell_size)
    width = 180.0 / float(orientations)
    cells = np.zeros((bins, bins, orientations), dtype=np.float32)
    for row in range(bins):
        for col in range(bins):
            cell_mag = magnitude[row * cell_size : (row + 1) * cell_size, col * cell_size : (col + 1) * cell_size]
            cell_ang = angle[row * cell_size : (row + 1) * cell_size, col * cell_size : (col + 1) * cell_size]
            position = cell_ang / width
            lower = np.floor(position).astype(np.int32) % orientations
            upper = (lower + 1) % orientations
            fraction = position - np.floor(position)
            np.add.at(cells[row, col], lower, cell_mag * (1.0 - fraction))
            np.add.at(cells[row, col], upper, cell_mag * fraction)

    descriptors: list[np.ndarray] = []
    for row in range(bins - 1):
        for col in range(bins - 1):
            block = cells[row : row + 2, col : col + 2].reshape(-1)
            norm = float(np.linalg.norm(block))
            if norm > 0:
                block = block / norm
                np.clip(block, 0.0, 0.2, out=block)
                clipped = float(np.linalg.norm(block))
                if clipped > 0:
                    block = block / clipped
            descriptors.append(block)
    return np.concatenate(descriptors).astype(np.float32)


class HOGFeatureExtractor(BaseEstimator, TransformerMixin):
    """sklearn transformer wrapping :func:`hog_features`."""

    def __init__(
        self,
        image_size: int = 64,
        cell_size: int = 8,
        orientations: int = 9,
    ) -> None:
        self.image_size = int(image_size)
        self.cell_size = int(cell_size)
        self.orientations = int(orientations)

    def fit(self, X: Iterable[np.ndarray], y: Any = None) -> "HOGFeatureExtractor":
        return self

    def transform(self, X: Iterable[np.ndarray]) -> np.ndarray:
        features = [
            hog_features(
                image,
                image_size=self.image_size,
                cell_size=self.cell_size,
                orientations=self.orientations,
            )
            for image in X
        ]
        if not features:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack(features)
