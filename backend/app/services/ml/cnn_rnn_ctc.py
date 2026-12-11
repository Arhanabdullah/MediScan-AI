"""CNN-RNN-CTC OCR model (TensorFlow 2 / Keras).

Faithful reimplementation of the ``ocr/1.cnn-rnn-ctc.ipynb`` notebook from
mesolitica/NLP-Models-Tensorflow, ported from its original TensorFlow 1.x
graph API to TensorFlow 2 / Keras while keeping the model exactly:

* 60x240 single-channel grayscale input, pixels scaled to ``[0, 1]``;
* four ``conv2d 3x3`` (stride 1, ``SAME``) + BatchNorm + leaky-ReLU(0.01)
  blocks with ``max_pool 2x2`` stride 2 after each, filters 64/128/128/128
  (the fourth conv emits ``max_stepsize`` = 128 channels);
* spatial map flattened, transposed to put channels as timesteps
  (``[B, max_stepsize, 4*15]`` sequence into the RNN);
* two stacked unidirectional LSTM cells (``num_hidden`` = 256);
* per-timestep dense projection to ``num_classes = len(charset) + 2``;
* CTC loss (``tf.nn.ctc_loss``, blank index 0) and CTC decoding.

Original hyperparameters (kept as defaults): image_height=60, image_width=240,
image_channel=1, max_stepsize=128, num_hidden=256, epoch=20, batch_size=128,
initial_learning_rate=1e-3. Charset default ``'0123456789+-*()'`` (the Baidu
arithmetic dataset the notebook trains on); index 0 is the CTC blank, characters
are 1..N, and index ``num_classes - 1`` is reserved/unused. The original
notebook leaves CTC blank placement at the TensorFlow-1 default
(``num_classes - 1``); this port uses an explicit ``blank_index=0`` consistent
with its own decoding, which is a correctness fix rather than a change to the
model. BatchNorm uses moving statistics at inference (the original recomputed
batch statistics at inference time); no checkpoint compatibility is claimed.
No trained weights ship with this repository.

TensorFlow is an optional dependency, imported lazily. Pure preprocessing,
charset, CTC decoding, label sparsifying helpers and sparse-label packing are
implemented in NumPy so they can be used and tested without TensorFlow.
"""

from __future__ import annotations

import importlib.util
import os
import threading
from typing import Any

import cv2
import numpy as np

IMAGE_HEIGHT = 60
IMAGE_WIDTH = 240
IMAGE_CHANNEL = 1
MAX_STEPSIZE = 128
NUM_HIDDEN = 256
DEFAULT_FILTERS: tuple[int, ...] = (64, 128, 128, 128)
LEAKY_ALPHA = 0.01
DEFAULT_BATCH_NORM_MOMENTUM = 0.99
DEFAULT_BATCH_NORM_EPSILON = 0.001

# Original notebook charset for the Baidu arithmetic dataset.
DEFAULT_CHARSET = "0123456789+-*()"
BLANK_INDEX = 0  # SPACE_INDEX in the original notebook; CTC blank label
BLANK_TOKEN = ""  # SPACE_TOKEN in the original notebook
NUM_CLASSES_PADDING = 2  # blank + one reserved unused slot: len(charset) + 2
DEFAULT_BEAM_WIDTH = 100  # tf.nn.ctc_beam_search_decoder default in the notebook

_tf_lock = threading.Lock()
_tf_module: Any = None


def _import_tensorflow() -> Any:
    """Import TensorFlow once, raising a clear optional-dependency error."""
    global _tf_module
    with _tf_lock:
        if _tf_module is not None:
            return _tf_module
        if importlib.util.find_spec("tensorflow") is None:
            raise ImportError(
                "TensorFlow is not installed. Install the optional OCR "
                "requirements: pip install -r requirements-ocr-tf.txt"
            )
        # Keep TF runtime noise out of pipeline logs; honour an explicit setting.
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf  # optional dependency - imported only when used

        _tf_module = tf
        return tf


def tensorflow_available() -> bool:
    """True when TensorFlow can be imported in this environment."""
    try:
        _import_tensorflow()
    except ImportError:
        return False
    except Exception:  # broken installation must not break the app
        return False
    return True


# --------------------------------------------------------------------------
# Charset handling
# --------------------------------------------------------------------------


def normalise_charset(charset: str | list[str] | tuple[str, ...]) -> list[str]:
    """Ordered unique symbols (blank reserved separately at index 0)."""
    if isinstance(charset, str):
        symbols = list(charset)
    else:
        symbols = [str(item) for item in charset]
    seen: list[str] = []
    for symbol in symbols:
        if symbol == BLANK_TOKEN:
            continue  # index 0 is reserved for the CTC blank
        if symbol not in seen:
            seen.append(symbol)
    return seen


def num_classes_for_charset(charset: str | list[str] | tuple[str, ...]) -> int:
    """num_classes = len(charset) + 2 (CTC blank + one unused slot)."""
    return len(normalise_charset(charset)) + NUM_CLASSES_PADDING


def build_charset(
    charset: str | list[str] | tuple[str, ...],
) -> tuple[list[str], dict[str, int], dict[int, str], int]:
    """Return (symbols, encode_maps, decode_maps, num_classes).

    ``encode_maps[char] = index + 1``; index ``BLANK_INDEX`` (0) is the CTC
    blank decoded as ``BLANK_TOKEN``; index ``num_classes - 1`` is reserved.
    """
    symbols = normalise_charset(charset)
    encode_maps = {symbol: index + 1 for index, symbol in enumerate(symbols)}
    decode_maps: dict[int, str] = {BLANK_INDEX: BLANK_TOKEN}
    decode_maps.update({index + 1: symbol for index, symbol in enumerate(symbols)})
    num_classes = len(symbols) + NUM_CLASSES_PADDING
    return symbols, encode_maps, decode_maps, num_classes


def encode_label(text: str, encode_maps: dict[str, int]) -> list[int]:
    """Encode a label string to class indices; unknown chars raise ValueError."""
    encoded: list[int] = []
    for char in text:
        if char not in encode_maps:
            raise ValueError(f"Character {char!r} is not in the model charset")
        encoded.append(encode_maps[char])
    return encoded


def ids_to_text(ids: list[int] | np.ndarray, decode_maps: dict[int, str], blank_index: int = BLANK_INDEX) -> str:
    """Map decoded class indices back to a string, dropping blank/unknown ids."""
    out: list[str] = []
    for index in ids:
        index = int(index)
        if index == blank_index or index < 0:
            continue
        symbol = decode_maps.get(index)
        if symbol:  # skips BLANK_TOKEN and the reserved unused slot
            out.append(symbol)
    return "".join(out)


# --------------------------------------------------------------------------
# Image preparation (matches the notebook: grayscale, resize 60x240, /255)
# --------------------------------------------------------------------------


def image_to_grayscale_float(image: np.ndarray) -> np.ndarray:
    """Convert uint8/float, gray/BGR/BGRA input to float32 in ``[0, 1]``."""
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("Cannot prepare an empty image for CNN-RNN-CTC")
    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        elif channels == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif channels == 1:
            arr = arr[..., 0]
        else:
            raise ValueError(f"Unsupported image shape: {arr.shape}")
    if arr.ndim != 2:
        raise ValueError(f"Unsupported image shape: {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
        finite_max = float(arr.max()) if arr.size else 0.0
        if finite_max > 1.0 + 1e-6:  # float image on a 0..255 scale
            arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    return arr


def prepare_image(
    image: np.ndarray,
    image_height: int = IMAGE_HEIGHT,
    image_width: int = IMAGE_WIDTH,
) -> np.ndarray:
    """Return a float32 ``[1, image_height, image_width, 1]`` model input."""
    gray = image_to_grayscale_float(image)
    resized = cv2.resize(gray, (int(image_width), int(image_height)), interpolation=cv2.INTER_AREA)
    resized = np.clip(resized.astype(np.float32), 0.0, 1.0)
    return resized.reshape(1, int(image_height), int(image_width), IMAGE_CHANNEL)


# --------------------------------------------------------------------------
# CTC decoding (pure NumPy; matches CTC blank=0 + no blank-padding semantics)
# --------------------------------------------------------------------------


def _logaddexp(a: float, b: float) -> float:
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    if a < b:
        a, b = b, a
    return a + float(np.log1p(np.exp(b - a)))


def _log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_z


def ctc_greedy_decode(
    logits: np.ndarray,
    blank_index: int = BLANK_INDEX,
    merge_repeated: bool = True,
) -> list[int]:
    """Best-path CTC decode of a ``[T, num_classes]`` logit matrix to ids.

    Per-timestep argmax, then collapse consecutive repeats and drop blanks.
    """
    logits = np.asarray(logits)
    if logits.size == 0:
        return []
    if logits.ndim == 3:
        logits = logits.reshape(-1, logits.shape[-1])
    ids = logits.argmax(axis=-1).astype(int).tolist()
    out: list[int] = []
    previous = -1
    for index in ids:
        if index != blank_index and (not merge_repeated or index != previous):
            out.append(index)
        previous = index
    return out


def ctc_beam_search_decode(
    logits: np.ndarray,
    blank_index: int = BLANK_INDEX,
    beam_width: int = DEFAULT_BEAM_WIDTH,
) -> list[int]:
    """CTC prefix beam search over a ``[T, num_classes]`` logit matrix.

    Standard CTC prefix beam search tracking ``(log p_blank, log p_non_blank)``
    per prefix; output is CTC-collapsed (repeats merged, blanks removed).
    ``merge_repeated=False`` semantics of the source notebook is subsumed by
    CTC itself; adjacent output duplicates require an intervening blank.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if logits.size == 0:
        return []
    if logits.ndim == 3:
        logits = logits.reshape(-1, logits.shape[-1])
    num_timesteps, num_classes = logits.shape
    log_probs = _log_softmax(logits, axis=1)
    neg_inf = float("-inf")
    # prefix -> (log prob alignment ends in blank, log prob ends in non-blank)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}

    for t in range(num_timesteps):
        next_beams: dict[tuple[int, ...], list[float]] = {}

        def add(prefix: tuple[int, ...], which: int, value: float) -> None:
            slot = next_beams.setdefault(prefix, [neg_inf, neg_inf])
            slot[which] = _logaddexp(slot[which], value)

        for prefix, (p_blank, p_non_blank) in beams.items():
            for c in range(num_classes):
                p = float(log_probs[t, c])
                if p == neg_inf:
                    continue
                if c == blank_index:
                    add(prefix, 0, _logaddexp(p_blank, p_non_blank) + p)
                    continue
                last = prefix[-1] if prefix else None
                new_prefix = prefix + (c,)
                if c == last:
                    # consecutive repeat collapses into the existing prefix...
                    add(prefix, 1, p_non_blank + p)
                    # ...a blank-separated repeat appends a new occurrence
                    add(new_prefix, 1, p_blank + p)
                else:
                    add(new_prefix, 1, _logaddexp(p_blank, p_non_blank) + p)

        ordered = sorted(
            next_beams.items(),
            key=lambda item: _logaddexp(item[1][0], item[1][1]),
            reverse=True,
        )
        beams = {prefix: (scores[0], scores[1]) for prefix, scores in ordered[: max(1, int(beam_width))]}

    if not beams:
        return []
    best = max(beams.items(), key=lambda item: _logaddexp(item[1][0], item[1][1]))
    return list(best[0])


def ctc_decode(
    logits: np.ndarray,
    decode_maps: dict[int, str],
    *,
    blank_index: int = BLANK_INDEX,
    method: str = "beam_search",
    beam_width: int = DEFAULT_BEAM_WIDTH,
) -> str:
    """Decode a ``[T, num_classes]`` logit matrix to text."""
    if method == "greedy":
        ids = ctc_greedy_decode(logits, blank_index=blank_index)
    elif method == "beam_search":
        ids = ctc_beam_search_decode(logits, blank_index=blank_index, beam_width=beam_width)
    else:
        raise ValueError(f"Unknown CTC decode method: {method!r}")
    return ids_to_text(ids, decode_maps, blank_index=blank_index)


# --------------------------------------------------------------------------
# Label packing (pure helpers; original notebook cell 7 verbatim semantics)
# --------------------------------------------------------------------------


def sparse_tuple_from_label(
    sequences: list[list[int]], dtype: Any = np.int32
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack label sequences into (indices, values, shape) sparse-tensor arrays."""
    indices: list[tuple[int, int]] = []
    values: list[int] = []
    for n, seq in enumerate(sequences):
        indices.extend((n, i) for i in range(len(seq)))
        values.extend(int(v) for v in seq)
    indices_arr = np.asarray(indices, dtype=np.int64).reshape(-1, 2)
    values_arr = np.asarray(values, dtype=dtype)
    max_len = max((len(seq) for seq in sequences), default=0)
    width = (indices_arr[:, 1].max() + 1) if indices_arr.size else max_len
    shape = np.asarray([len(sequences), int(width)], dtype=np.int64)
    return indices_arr, values_arr, shape


def pad_sentence_batch(sentence_batch: list[list[int]], pad_int: int) -> tuple[list[list[int]], list[int]]:
    """Right-pad sequences to equal length; return (padded, original_lengths)."""
    padded_seqs: list[list[int]] = []
    seq_lens: list[int] = []
    max_sentence_len = max((len(sentence) for sentence in sentence_batch), default=0)
    for sentence in sentence_batch:
        padded_seqs.append(list(sentence) + [pad_int] * (max_sentence_len - len(sentence)))
        seq_lens.append(len(sentence))
    return padded_seqs, seq_lens


def sparse_label_tensor(sequences: list[list[int]], tf: Any) -> Any:
    """Build a ``tf.SparseTensor`` of labels from packed sparse tuples."""
    indices, values, shape = sparse_tuple_from_label(sequences)
    return tf.SparseTensor(indices=indices, values=values, dense_shape=shape)


def dense_label_tensor(sequences: list[list[int]], pad_int: int = -1) -> np.ndarray:
    """Right-pad label sequences into an int32 ``[B, max_len]`` array.

    ``pad_int`` (-1) is never a valid class id (labels are 1..N; 0 is CTC
    blank), matching ``tf.nn.ctc_loss`` dense-label padding.
    """
    padded, _ = pad_sentence_batch(sequences, pad_int)
    return np.asarray(padded, dtype=np.int32)


# --------------------------------------------------------------------------
# Model construction (TensorFlow 2 / Keras; faithful port of notebook cell 6)
# --------------------------------------------------------------------------


def _ceil_div(value: int, divisor: int) -> int:
    return -(-int(value) // int(divisor))


def pooled_spatial_size(size: int, num_pools: int) -> int:
    """Spatial size after ``num_pools`` stride-2 ``SAME`` max-pools."""
    out = int(size)
    for _ in range(num_pools):
        out = _ceil_div(out, 2)
    return out


def build_cnn_rnn_ctc_model(
    *,
    image_height: int = IMAGE_HEIGHT,
    image_width: int = IMAGE_WIDTH,
    num_classes: int,
    max_stepsize: int = MAX_STEPSIZE,
    num_hidden: int = NUM_HIDDEN,
    filters: tuple[int, ...] = DEFAULT_FILTERS,
    leaky_alpha: float = LEAKY_ALPHA,
    name: str = "cnn_rnn_ctc",
) -> Any:
    """Build the Keras CNN-RNN-CTC model. Returns a ``tf.keras.Model``.

    Output shape ``[batch, timesteps, num_classes]`` where
    ``timesteps == filters[-1]`` (``max_stepsize`` = 128 in the original).
    """
    tf = _import_tensorflow()
    keras = tf.keras
    layers = keras.layers

    if not filters:
        raise ValueError("filters must contain at least one conv block")
    # The original sets the fourth conv's filter count to `max_stepsize` (128),
    # which becomes the RNN timestep count after the channels-to-time reshape.
    # `max_stepsize` therefore controls the last conv filter and sequence length.
    filters = tuple(int(f) for f in filters)
    if max_stepsize != filters[-1]:
        filters = filters[:-1] + (int(max_stepsize),)

    inputs = keras.Input(shape=(int(image_height), int(image_width), IMAGE_CHANNEL), name="image")
    x = inputs
    num_pools = len(filters)
    for index, num_filters in enumerate(filters, start=1):
        x = layers.Conv2D(num_filters, kernel_size=3, strides=1, padding="same", name=f"cnn-{index}")(x)
        x = layers.BatchNormalization(
            momentum=DEFAULT_BATCH_NORM_MOMENTUM,
            epsilon=DEFAULT_BATCH_NORM_EPSILON,
            name=f"bn{index}",
        )(x)
        # leaky-ReLU; `negative_slope` works in both Keras 2 and Keras 3
        x = layers.ReLU(negative_slope=leaky_alpha, name=f"leaky_relu_{index}")(x)
        x = layers.MaxPooling2D(pool_size=2, strides=2, padding="same", name=f"max_pool_{index}")(x)

    pooled_h = pooled_spatial_size(image_height, num_pools)
    pooled_w = pooled_spatial_size(image_width, num_pools)
    channels = filters[-1]
    # original: tf.reshape [B, H*W, C] -> transpose [B, C, H*W] -> [B, C, 4*15]
    x = layers.Reshape((pooled_h * pooled_w, channels), name="flatten_spatial")(x)
    x = layers.Permute((2, 1), name="channels_to_time")(x)
    x = layers.Reshape((channels, pooled_h * pooled_w), name="sequence_input")(x)

    x = layers.LSTM(int(num_hidden), return_sequences=True, name="lstm_1")(x)
    x = layers.LSTM(int(num_hidden), return_sequences=True, name="lstm_2")(x)
    outputs = layers.Dense(int(num_classes), name="time_distributed_dense")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=name)
    return model


def _tf_ctc_loss(
    tf: Any,
    *,
    labels: Any,
    logits: Any,
    logit_length: Any,
    label_length: Any,
    blank_index: int,
    logits_time_major: bool = True,
) -> Any:
    """``tf.nn.ctc_loss`` with version-tolerant keyword dispatch.

    TensorFlow 2 uses ``logits`` + ``logit_length`` + ``label_length`` +
    ``blank_index``; older/aliased forms use ``inputs``/``sequence_length``.
    Unknown keywords are dropped so a stricter signature cannot break training.
    """
    import inspect

    fn = tf.nn.ctc_loss
    try:
        params = inspect.signature(fn).parameters
    except (ValueError, TypeError):  # pragma: no cover - C/bound builtins
        params = {}
    call: dict[str, Any] = {"labels": labels, "logits_time_major": logits_time_major}
    call["logits" if (not params or "logits" in params) else "inputs"] = logits
    if not params or "logit_length" in params:
        call["logit_length"] = logit_length
    if not params or "sequence_length" in params:
        call["sequence_length"] = logit_length
    if not params or "label_length" in params:
        call["label_length"] = label_length
    if not params or "blank_index" in params:
        call["blank_index"] = int(blank_index)
    if params:
        if "time_major" in params and "logits_time_major" not in params:
            call["time_major"] = logits_time_major
            call.pop("logits_time_major", None)
        keep = set(params) | {"labels", "logits", "inputs"}
        call = {key: value for key, value in call.items() if key in keep}
    return fn(**call)


def ctc_loss_from_logits(
    labels: Any,
    logits_time_batch_classes: Any,
    logit_length: Any,
    tf: Any | None = None,
    blank_index: int = BLANK_INDEX,
    label_length: Any | None = None,
    label_pad_int: int = -1,
) -> Any:
    """CTC loss via ``tf.nn.ctc_loss``; ``logits_time_batch_classes`` is ``[time, batch, C]``.

    ``labels`` may be a ``tf.SparseTensor`` or a dense int32 ``[batch, max_len]``
    tensor padded with ``label_pad_int`` (-1); ``label_length`` (per-sample
    label lengths) defaults to the count of non-pad entries. ``logit_length``
    is the per-sample timestep count (``max_stepsize``). ``blank_index`` = 0.
    Returns mean per-sample CTC loss.
    """
    if tf is None:
        tf = _import_tensorflow()
    logit_length = tf.cast(logit_length, tf.int32)
    if label_length is not None:
        label_length = tf.cast(label_length, tf.int32)
    elif isinstance(labels, tf.SparseTensor) or hasattr(labels, "dense_shape"):
        label_length = tf.math.bincount(tf.cast(labels.indices[:, 0], tf.int32), dtype=tf.int32)
    else:
        labels_dense = tf.cast(labels, tf.int32)
        label_length = tf.reduce_sum(tf.cast(tf.not_equal(labels_dense, int(label_pad_int)), tf.int32), axis=1)
    per_sample = _tf_ctc_loss(  # type: ignore[name-defined]
        tf,
        labels=labels,
        logits=logits_time_batch_classes,
        logit_length=logit_length,
        label_length=label_length,
        blank_index=int(blank_index),
    )
    return tf.reduce_mean(per_sample)
