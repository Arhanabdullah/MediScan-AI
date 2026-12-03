"""Word-crop segmentation for handwritten prescription images.

The segmenter deliberately avoids taking the first N contours in raster order.
It deskews the page, removes long ruled lines, groups ink into text lines with a
horizontal projection, and only then finds word-sized regions inside each line.
When more candidates are found than the configured budget allows, crops are
ranked by area and ink density and returned in reading order.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np

from app.config import settings


class WordCrop(NamedTuple):
    """A detected word crop with its position in the deskewed working image."""

    image: np.ndarray
    x: int
    y: int
    width: int
    height: int


def _odd(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 else value + 1


def _to_gray(image: np.ndarray) -> np.ndarray | None:
    if image is None or getattr(image, "size", 0) == 0:
        return None
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] in {1, 3, 4}:
        if image.shape[2] == 1:
            return image[:, :, 0]
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return None


def _adaptive_binary(gray: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Threshold ink locally so uneven lighting does not create page-wide blobs."""
    height, width = gray.shape[:2]
    if min(height, width) < 3:
        return np.zeros_like(gray)
    configured_block = cfg.get("adaptive_block_size")
    if configured_block is not None:
        block = _odd(int(configured_block))
    else:
        block = _odd(min(101, max(15, min(height, width) // 15)))
    block = min(block, _odd(min(height, width)))
    constant = float(cfg.get("adaptive_c", 10))
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        constant,
    )


def _remove_ruled_lines(binary: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Remove long horizontal and vertical rules with morphological opening."""
    height, width = binary.shape[:2]
    ratio = float(cfg.get("line_kernel_ratio", 0.20))
    minimum = int(cfg.get("line_min_length", 40))
    horizontal = max(minimum, int(width * ratio))
    vertical = max(minimum, int(height * ratio))

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical))
    horizontal_lines = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=1
    )
    vertical_lines = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, vertical_kernel, iterations=1
    )
    lines = cv2.bitwise_or(horizontal_lines, vertical_lines)
    return cv2.subtract(binary, lines)


def _clean_components(binary: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Drop salt noise and page-sized framing components before projection."""
    height, width = binary.shape[:2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    min_area = int(cfg.get("min_component_area", 3))
    for index in range(1, count):
        x, y, component_width, component_height, area = stats[index]
        if area < min_area:
            continue
        if component_width >= 0.98 * width and component_height >= 0.98 * height:
            continue
        cleaned[labels == index] = 255
    return cleaned


def _rotate(image: np.ndarray, angle: float, border_value: int) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _projection_score(binary: np.ndarray, angle: float) -> float:
    rotated = _rotate(binary, angle, 0) if abs(angle) > 1e-6 else binary
    rows = rotated.sum(axis=1, dtype=np.float64)
    if rows.size == 0:
        return 0.0
    return float(np.var(rows))


def _estimate_skew_angle(binary: np.ndarray, cfg: dict[str, Any]) -> float:
    """Find the rotation that makes text rows most compact in projection."""
    max_angle = abs(float(cfg.get("deskew_max_angle", 8)))
    step = abs(float(cfg.get("deskew_step", 1.0)))
    if max_angle <= 0 or step <= 0 or binary.size == 0:
        return 0.0

    sample = binary
    height, width = binary.shape[:2]
    scale = min(1.0, 1000.0 / max(height, width))
    if scale < 1.0:
        sample = cv2.resize(
            binary,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_NEAREST,
        )

    coarse = np.arange(-max_angle, max_angle + step * 0.5, step)
    coarse_scores = [_projection_score(sample, float(angle)) for angle in coarse]
    best_score = max(coarse_scores, default=0.0)
    if best_score <= 0:
        return 0.0
    best_angle = float(coarse[int(np.argmax(coarse_scores))])

    fine_step = step / 5.0
    fine = np.arange(best_angle - step, best_angle + step + fine_step * 0.5, fine_step)
    fine_scores = [_projection_score(sample, float(angle)) for angle in fine]
    best_angle = float(fine[int(np.argmax(fine_scores))])
    if abs(best_angle) < float(cfg.get("deskew_min_angle", 0.1)):
        return 0.0
    return best_angle


def _line_bands(binary: np.ndarray, cfg: dict[str, Any]) -> list[tuple[int, int]]:
    """Group rows containing ink into text-line bands."""
    height, _ = binary.shape[:2]
    row_ink = (binary > 0).sum(axis=1)
    active = row_ink > 0
    if not active.any():
        return []

    runs: list[tuple[int, int]] = []
    start: int | None = None
    for y, has_ink in enumerate(active):
        if has_ink and start is None:
            start = y
        elif not has_ink and start is not None:
            runs.append((start, y - 1))
            start = None
    if start is not None:
        runs.append((start, height - 1))

    gap = max(1, int(cfg.get("line_gap", max(1, round(height * 0.004)))))
    merged: list[list[int]] = []
    for top, bottom in runs:
        if merged and top - merged[-1][1] <= gap:
            merged[-1][1] = bottom
        else:
            merged.append([top, bottom])

    minimum_height = max(3, int(cfg.get("min_line_height", 4)))
    padding = max(0, int(cfg.get("line_padding", 2)))
    bands: list[tuple[int, int]] = []
    for top, bottom in merged:
        if bottom - top + 1 < minimum_height:
            continue
        bands.append((max(0, top - padding), min(height, bottom + padding + 1)))
    return bands


def _column_runs(active: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for x, has_ink in enumerate(active):
        if has_ink and start is None:
            start = x
        elif not has_ink and start is not None:
            runs.append((start, x - 1))
            start = None
    if start is not None:
        runs.append((start, len(active) - 1))
    return runs


def _word_candidates(
    binary: np.ndarray,
    line_index: int,
    top: int,
    bottom: int,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Find word-sized regions inside one text-line band.

    Letters touch or are a few pixels apart; spaces between words are wider.
    Splitting on column gaps therefore avoids horizontal dilation joining an
    entire line into one crop.
    """
    band = binary[top:bottom, :]
    if band.size == 0 or not band.any():
        return []

    active = (band > 0).any(axis=0)
    runs = _column_runs(active)
    if not runs:
        return []

    line_height = bottom - top
    gap_ratio = float(cfg.get("word_gap_ratio", 0.20))
    minimum_gap = int(cfg.get("word_gap_min", 3))
    maximum_gap = int(cfg.get("word_gap_max", 14))
    gap_limit = min(
        maximum_gap,
        max(minimum_gap, int(round(line_height * gap_ratio))),
    )
    groups: list[list[int]] = []
    for left, right in runs:
        if groups and left - groups[-1][1] - 1 <= gap_limit:
            groups[-1][1] = right
        else:
            groups.append([left, right])

    min_width = int(cfg.get("min_word_width", 10))
    min_height = int(cfg.get("min_word_height", 10))
    min_density = float(cfg.get("min_ink_density", 0.01))
    page_width = binary.shape[1]
    page_height = binary.shape[0]
    candidates: list[dict[str, Any]] = []
    for left, right in groups:
        width = right - left + 1
        if width < min_width:
            continue
        region = band[:, left : right + 1]
        rows = np.flatnonzero(region.any(axis=1))
        if rows.size == 0:
            continue
        top_offset = int(rows[0])
        bottom_offset = int(rows[-1])
        height = bottom_offset - top_offset + 1
        if height < min_height:
            continue
        if width >= 0.95 * page_width and height < 0.08 * page_height:
            # A residual rule rather than a word.
            continue
        word_region = region[top_offset : bottom_offset + 1, :]
        area = width * height
        ink = int(cv2.countNonZero(word_region))
        density = ink / area
        if density < min_density:
            continue
        candidates.append(
            {
                "line": line_index,
                "x": left,
                "y": top + top_offset,
                "width": width,
                "height": height,
                "area": area,
                "density": density,
                "score": float(np.sqrt(area) * (0.5 + density)),
            }
        )
    return candidates


def _crop_from_box(
    gray: np.ndarray,
    candidate: dict[str, Any],
    padding: int,
) -> WordCrop | None:
    height, width = gray.shape[:2]
    left = max(0, int(candidate["x"]) - padding)
    right = min(width, int(candidate["x"]) + int(candidate["width"]) + padding)
    top = max(0, int(candidate["y"]) - padding)
    bottom = min(height, int(candidate["y"]) + int(candidate["height"]) + padding)
    if right <= left or bottom <= top:
        return None
    crop = gray[top:bottom, left:right]
    crop = cv2.copyMakeBorder(
        crop,
        padding,
        padding,
        padding,
        padding,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    return WordCrop(
        crop,
        int(candidate["x"]),
        int(candidate["y"]),
        int(candidate["width"]),
        int(candidate["height"]),
    )


def _write_debug(
    debug_dir: str | Path,
    crops: list[WordCrop],
    page: np.ndarray,
    candidates: list[dict[str, Any]],
) -> None:
    target = Path(debug_dir)
    target.mkdir(parents=True, exist_ok=True)
    annotated = page.copy()
    if annotated.ndim == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)
    for index, (crop, candidate) in enumerate(zip(crops, candidates), start=1):
        filename = f"crop_{index:04d}.png"
        cv2.imwrite(str(target / filename), crop.image)
        cv2.rectangle(
            annotated,
            (crop.x, crop.y),
            (crop.x + crop.width, crop.y + crop.height),
            (0, 200, 0),
            2,
        )
        cv2.putText(
            annotated,
            str(index),
            (crop.x, max(12, crop.y - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 200, 0),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(target / "annotated.png"), annotated)


def segment_words(image: np.ndarray, config: dict | None = None) -> list[WordCrop]:
    """Return word crops from a prescription image in true reading order.

    The page is deskewed, thresholded adaptively, stripped of long rules, split
    into text lines by horizontal projection and then into words. If more crop
    candidates exist than ``max_words``, the largest and densest are kept and
    re-sorted by line and x position before returning.
    """
    cfg: dict[str, Any] = dict(config or settings.handwriting.get("segmentation", {}))
    gray = _to_gray(image)
    if gray is None:
        return []

    if image.ndim == 3 and image.shape[2] == 4:
        page = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        page = image.copy()
    else:
        page = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    binary = _clean_components(
        _remove_ruled_lines(_adaptive_binary(gray, cfg), cfg), cfg
    )
    angle = _estimate_skew_angle(binary, cfg)
    minimum_angle = float(cfg.get("deskew_min_angle", 0.1))
    if abs(angle) >= minimum_angle:
        gray = _rotate(gray, angle, 255)
        page = _rotate(page, angle, 255)
        binary = _clean_components(
            _remove_ruled_lines(_adaptive_binary(gray, cfg), cfg), cfg
        )

    candidates: list[dict[str, Any]] = []
    for line_index, (top, bottom) in enumerate(_line_bands(binary, cfg)):
        candidates.extend(_word_candidates(binary, line_index, top, bottom, cfg))

    max_words = max(1, int(cfg.get("max_words", 30)))
    if len(candidates) > max_words:
        selected = sorted(candidates, key=lambda item: item["score"], reverse=True)[
            :max_words
        ]
    else:
        selected = list(candidates)
    selected.sort(key=lambda item: (item["line"], item["x"]))

    padding = max(0, int(cfg.get("crop_padding", 4)))
    crops: list[WordCrop] = []
    matched_candidates: list[dict[str, Any]] = []
    for candidate in selected:
        crop = _crop_from_box(gray, candidate, padding)
        if crop is not None:
            crops.append(crop)
            matched_candidates.append(candidate)

    debug_dir = os.getenv("SEGMENT_DEBUG_DIR", "").strip()
    if debug_dir:
        _write_debug(debug_dir, crops, page, matched_candidates)
    return crops
