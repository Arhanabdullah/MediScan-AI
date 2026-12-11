"""Tests for the CNN-RNN-CTC OCR model + engine.

TensorFlow is an optional dependency, so these tests exercise the pure NumPy
preprocessing / charset / CTC decoding / label-packing helpers without it, and
verify the engine fails safe when TensorFlow or a trained artifact is absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ml.cnn_rnn_ctc import (
    BLANK_INDEX,
    BLANK_TOKEN,
    DEFAULT_CHARSET,
    DEFAULT_FILTERS,
    IMAGE_CHANNEL,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_STEPSIZE,
    NUM_CLASSES_PADDING,
    build_charset,
    ctc_beam_search_decode,
    ctc_decode,
    ctc_greedy_decode,
    encode_label,
    ids_to_text,
    image_to_grayscale_float,
    normalise_charset,
    num_classes_for_charset,
    pad_sentence_batch,
    pooled_spatial_size,
    prepare_image,
    sparse_tuple_from_label,
    tensorflow_available,
)
from app.services.ocr import CNNRNNCTCEngine, OCRRegistry, extract_text
from config.loader import load_ocr_config


def _logits_from_argmax(ids: list[int], num_classes: int, strength: float = 12.0) -> np.ndarray:
    """Build a [T, num_classes] logit matrix whose per-row argmax is `ids`."""
    logits = np.full((len(ids), num_classes), -strength, dtype=np.float64)
    for t, index in enumerate(ids):
        logits[t, index] = strength
    return logits


# --------------------------------------------------------------------------
# Charset
# --------------------------------------------------------------------------


def test_default_charset_matches_original_notebook() -> None:
    assert DEFAULT_CHARSET == "0123456789+-*()"
    symbols, encode_maps, decode_maps, num_classes = build_charset(DEFAULT_CHARSET)
    assert symbols == list(DEFAULT_CHARSET)
    assert len(DEFAULT_CHARSET) == 15
    assert num_classes == len(DEFAULT_CHARSET) + NUM_CLASSES_PADDING == 17
    assert num_classes_for_charset(DEFAULT_CHARSET) == 17
    # CTC blank index 0 -> '' ; characters 1..N ; index num_classes-1 reserved
    assert decode_maps[BLANK_INDEX] == BLANK_TOKEN == ""
    assert encode_maps["0"] == 1
    assert encode_maps[")"] == len(DEFAULT_CHARSET)
    assert num_classes - 1 not in decode_maps
    assert sorted(encode_maps.values()) == list(range(1, len(DEFAULT_CHARSET) + 1))


def test_normalise_charset_dedupes_and_drops_blank() -> None:
    assert normalise_charset("aab\0c") == ["a", "b", "\0", "c"]
    assert normalise_charset("aba") == ["a", "b"]
    assert normalise_charset(["a", "b", "a"]) == ["a", "b"]
    assert num_classes_for_charset("aa") == 1 + NUM_CLASSES_PADDING


def test_encode_label_and_unknown_character() -> None:
    _, encode_maps, _, _ = build_charset(DEFAULT_CHARSET)
    assert encode_label("1+(2)", encode_maps) == [encode_maps[c] for c in "1+(2)"]
    with pytest.raises(ValueError):
        encode_label("hello", encode_maps)  # 'h' not in arithmetic charset


def test_ids_to_text_skips_blank_and_unknown() -> None:
    _, _, decode_maps, num_classes = build_charset(DEFAULT_CHARSET)
    assert ids_to_text([1, BLANK_INDEX, 2, num_classes - 1, 999], decode_maps) == "01"
    assert ids_to_text([], decode_maps) == ""


# --------------------------------------------------------------------------
# Image preparation (grayscale, resize 60x240, scale to [0,1])
# --------------------------------------------------------------------------


def test_prepare_image_shape_and_range_uint8_grayscale() -> None:
    image = (np.random.rand(37, 113) * 255).astype(np.uint8)
    out = prepare_image(image)
    assert out.shape == (1, IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNEL)
    assert out.dtype == np.float32
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


def test_prepare_image_color_and_alpha_to_grayscale() -> None:
    bgr = np.zeros((50, 80, 3), dtype=np.uint8)
    bgr[..., 2] = 255  # red channel in BGR
    gray_bgr = image_to_grayscale_float(bgr)
    assert gray_bgr.shape == (50, 80)
    assert 0.0 <= float(gray_bgr.min()) and float(gray_bgr.max()) <= 1.0

    bgra = np.full((10, 10, 4), 255, dtype=np.uint8)
    assert image_to_grayscale_float(bgra).shape == (10, 10)

    single = np.full((10, 10, 1), 128, dtype=np.uint8)
    assert image_to_grayscale_float(single).shape == (10, 10)


def test_prepare_image_float_scaling() -> None:
    # float already in [0,1]
    assert float(prepare_image(np.ones((60, 240), dtype=np.float32)).max()) == pytest.approx(1.0)
    # float on a 0..255 scale is normalised
    scaled = prepare_image(np.full((60, 240), 255.0, dtype=np.float32))
    assert float(scaled.max()) == pytest.approx(1.0)
    # uint8 white -> 1.0
    assert float(prepare_image(np.full((60, 240), 255, dtype=np.uint8)).max()) == pytest.approx(1.0)


def test_prepare_image_empty_raises() -> None:
    with pytest.raises(ValueError):
        prepare_image(np.zeros((0, 0), dtype=np.uint8))


# --------------------------------------------------------------------------
# CTC decoding
# --------------------------------------------------------------------------


def test_ctc_greedy_collapses_repeats_and_removes_blank() -> None:
    # argmax per timestep; blank=0
    logits = _logits_from_argmax([1, 1, 0, 1, 2, 2, 0, 0, 2], num_classes=4)
    assert ctc_greedy_decode(logits, blank_index=0) == [1, 1, 2, 2]
    # consecutive repeats collapse; blank separates repeated labels
    assert ctc_greedy_decode(_logits_from_argmax([1, 1, 1], 4)) == [1]
    assert ctc_greedy_decode(_logits_from_argmax([1, 0, 1], 4)) == [1, 1]
    assert ctc_greedy_decode(np.zeros((0, 4))) == []
    assert ctc_greedy_decode(_logits_from_argmax([0, 0, 0], 4)) == []


def test_ctc_beam_search_matches_clear_sequences() -> None:
    _, _, decode_maps, num_classes = build_charset(DEFAULT_CHARSET)
    # sequence "1+(2)" with blanks + noise collapsed away
    argmax_ids = [encode_id for encode_id in [1, 0, 11, 12, 0, 2, 13, 14, 0]]
    logits = _logits_from_argmax(argmax_ids, num_classes)
    ids = ctc_beam_search_decode(logits, blank_index=0, beam_width=10)
    text = ids_to_text(ids, decode_maps)
    # sanity: beam search agrees with greedy on an unambiguous input
    assert ids == ctc_greedy_decode(logits, blank_index=0)
    assert isinstance(text, str)


def test_ctc_beam_search_repeated_characters() -> None:
    # output '11' requires a blank between repeats; consecutive repeats collapse
    assert ctc_beam_search_decode(_logits_from_argmax([1, 0, 1], 4), blank_index=0) == [1, 1]
    assert ctc_beam_search_decode(_logits_from_argmax([1, 1, 1], 4), blank_index=0) == [1]
    assert ctc_beam_search_decode(_logits_from_argmax([0, 0, 0], 4), blank_index=0) == []
    assert ctc_beam_search_decode(np.zeros((0, 4))) == []


def test_ctc_decode_dispatch_and_text_mapping() -> None:
    _, _, decode_maps, num_classes = build_charset(DEFAULT_CHARSET)
    logits = _logits_from_argmax([1, 0, 11, 12, 2, 13, 14], num_classes)  # '1' '+' '(' '2' ')'...
    greedy = ctc_decode(logits, decode_maps, method="greedy")
    beam = ctc_decode(logits, decode_maps, method="beam_search", beam_width=5)
    assert greedy == beam
    with pytest.raises(ValueError):
        ctc_decode(logits, decode_maps, method="nope")


# --------------------------------------------------------------------------
# Label packing (original notebook cell 7 semantics)
# --------------------------------------------------------------------------


def test_sparse_tuple_from_label() -> None:
    indices, values, shape = sparse_tuple_from_label([[1, 2, 3], [4, 5], []])
    assert indices.dtype == np.int64
    assert values.tolist() == [1, 2, 3, 4, 5]
    assert shape.tolist() == [3, 3]
    assert (indices == np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]])).all()
    # empty sequences do not crash; empty list is handled
    i2, v2, s2 = sparse_tuple_from_label([[], []])
    assert v2.tolist() == [] and s2.tolist() == [2, 0]


def test_pad_sentence_batch() -> None:
    padded, lengths = pad_sentence_batch([[1, 2, 3], [4]], pad_int=0)
    assert padded == [[1, 2, 3], [4, 0, 0]]
    assert lengths == [3, 1]


def test_dense_label_tensor_pads_with_minus_one() -> None:
    from app.services.ml.cnn_rnn_ctc import dense_label_tensor

    arr = dense_label_tensor([[1, 2, 3], [4]], pad_int=-1)
    assert arr.dtype == np.int32
    assert arr.tolist() == [[1, 2, 3], [4, -1, -1]]


def test_pooled_spatial_size_matches_same_stride2() -> None:
    # 4 stride-2 SAME pools on 60x240 -> 4x15 (original 4*15 sequence)
    assert pooled_spatial_size(IMAGE_HEIGHT, len(DEFAULT_FILTERS)) == 4
    assert pooled_spatial_size(IMAGE_WIDTH, len(DEFAULT_FILTERS)) == 15
    assert pooled_spatial_size(1, 1) == 1


def test_model_defaults_match_original_notebook() -> None:
    assert IMAGE_HEIGHT == 60 and IMAGE_WIDTH == 240 and IMAGE_CHANNEL == 1
    assert MAX_STEPSIZE == 128
    assert DEFAULT_FILTERS == (64, 128, 128, 128)
    assert DEFAULT_FILTERS[-1] == MAX_STEPSIZE


# --------------------------------------------------------------------------
# Engine wiring + safe fallback (no TensorFlow required)
# --------------------------------------------------------------------------


def test_engine_registered_in_registry() -> None:
    assert "cnn_rnn_ctc" in OCRRegistry.names()
    assert isinstance(OCRRegistry.get("cnn_rnn_ctc"), CNNRNNCTCEngine)
    assert "cnn_rnn_ctc" in load_ocr_config()["engines"]


def test_engine_defaults_off_and_fails_safe(tmp_path: Path) -> None:
    engine = CNNRNNCTCEngine(enabled=True, model_path=str(tmp_path / "nope"))
    assert engine.name == "cnn_rnn_ctc"
    assert engine.preferred_preprocess == "enhanced"
    if not tensorflow_available():
        assert engine.available() is False
    result = engine.extract(np.full((60, 240), 255, dtype=np.uint8))
    assert result.text == "" and result.engine.endswith("unavailable")


def test_engine_disabled_is_unavailable() -> None:
    engine = CNNRNNCTCEngine(enabled=False, model_path="data/models/cnn_rnn_ctc")
    assert engine.available() is False


def test_extract_text_unknown_artifact_returns_unavailable() -> None:
    result = extract_text(np.zeros((60, 240), dtype=np.uint8), "cnn_rnn_ctc")
    # disabled by default in ocr.yaml -> cleanly unavailable, never crashes
    assert result.engine == "cnn_rnn_ctc-unavailable"
    assert result.text == ""


def test_load_target_and_artifact_charset(tmp_path: Path) -> None:
    artifact = tmp_path / "model"
    artifact.mkdir()
    engine = CNNRNNCTCEngine(enabled=True, model_path=str(artifact))
    assert engine._load_target() is None
    (artifact / "model.keras").write_bytes(b"x")
    assert engine._load_target() == artifact / "model.keras"
    # keras file directly
    engine2 = CNNRNNCTCEngine(enabled=True, model_path=str(artifact / "model.keras"))
    assert engine2._load_target() == artifact / "model.keras"
    # charset.json read back
    (artifact / "charset.json").write_text(json.dumps({"charset": "abc123"}), encoding="utf-8")
    assert engine._artifact_charset() == "abc123"
    # metadata.json fallback
    (artifact / "charset.json").unlink()
    (artifact / "metadata.json").write_text(json.dumps({"charset": "xyz"}), encoding="utf-8")
    assert engine._artifact_charset() == "xyz"
    # charset list form
    (artifact / "metadata.json").write_text(json.dumps({"charset": ["a", "b", "c"]}), encoding="utf-8")
    assert engine._artifact_charset() == "abc"


def test_confidence_score_registered() -> None:
    from app.services.confidence import OCR_SCORES

    assert "cnn_rnn_ctc" in OCR_SCORES
    assert OCR_SCORES["cnn_rnn_ctc-unavailable"] <= OCR_SCORES["cnn_rnn_ctc"]


def test_training_script_dataset_loading(tmp_path: Path) -> None:
    import cv2

    from scripts.train_cnn_rnn_ctc import load_samples

    # three images
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((30, 100), 255, np.uint8))

    # baidu original format: one label per line, images named 0.png,1.png,...
    (tmp_path / "labels.txt").write_text("12+3\n(4)\n5-6\n", encoding="utf-8")
    baidu = load_samples(tmp_path, None, "baidu")
    assert [lab for _, lab in baidu] == ["12+3", "(4)", "5-6"]
    assert [p.name for p, _ in baidu] == ["0.png", "1.png", "2.png"]

    # pairs format (tab-separated; labels may contain spaces)
    (tmp_path / "labels.txt").write_text("0.png\t1 + 1\n1.png\t(4)\n2.png\t5 - 6\n", encoding="utf-8")
    pairs = load_samples(tmp_path, None, "pairs")
    assert [lab for _, lab in pairs] == ["1 + 1", "(4)", "5 - 6"]
    # auto-detects pairs
    assert [lab for _, lab in load_samples(tmp_path, None, "auto")] == ["1 + 1", "(4)", "5 - 6"]
