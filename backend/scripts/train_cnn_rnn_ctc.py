"""Train the CNN-RNN-CTC OCR model (optional TensorFlow).

Reimplementation of ``ocr/1.cnn-rnn-ctc.ipynb`` from
mesolitica/NLP-Models-Tensorflow as a reproducible training script. The model
itself lives in ``app.services.ml.cnn_rnn_ctc``; this script loads labelled
images, trains with CTC loss, evaluates character error rate, and writes a
gitignored artifact directory:

    <output>/model.keras      Keras model
    <output>/charset.json     {"charset": "...", num_classes, ...}
    <output>/metadata.json    metrics card (provenance, splits, note)

Dataset formats (``--labels-format``):
  * ``baidu`` (original notebook): ``--data-dir`` contains images named
    ``0.png, 1.png, ...`` and ``labels.txt`` with one label per line (the first
    whitespace token is used, matching ``i.split()[0]``); ``--labels`` may
    override the labels-file path.
  * ``pairs``: each non-empty line is ``<image><TAB><label>`` (or first-
    whitespace-split ``<image> <label>``); image paths are relative to
    ``--data-dir``. Labels may contain spaces when tab-separated.
  * ``auto`` (default): pick ``pairs`` when the first line names an existing
    image, else ``baidu``.

Original hyperparameters are defaults: epochs=20, batch_size=128, lr=1e-3,
image 60x240, max_stepsize=128, num_hidden=256, 0.2 validation split. The
default charset is the notebook's ``0123456789+-*()``; for prescription-text
OCR train on labelled images with ``--charset-from-data`` or a custom
``--charset`` including letters. Labels containing out-of-charset characters
are skipped and reported. No clinical accuracy claim is made.

Example (from backend/):
    pip install -r requirements-ocr-tf.txt
    python scripts/train_cnn_rnn_ctc.py --data-dir path/to/labelled --labels-format pairs --note "..."
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.evaluation import character_error_rate
from app.services.ml.cnn_rnn_ctc import (
    DEFAULT_CHARSET,
    DEFAULT_FILTERS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_STEPSIZE,
    NUM_HIDDEN,
    build_charset,
    build_cnn_rnn_ctc_model,
    ctc_beam_search_decode,
    ctc_loss_from_logits,
    dense_label_tensor,
    ids_to_text,
    prepare_image,
)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_OUTPUT = ROOT / "data" / "models" / "cnn_rnn_ctc"
DEFAULT_NOTE = (
    "CNN-RNN-CTC OCR ported from mesolitica/NLP-Models-Tensorflow. "
    "Trained on user-supplied labelled images; metrics are not a clinical accuracy claim."
)


# --------------------------------------------------------------------------
# Dataset loading
# --------------------------------------------------------------------------


def _find_image(data_dir: Path, stem: str) -> Path | None:
    direct = data_dir / stem
    if direct.is_file():
        return direct
    for ext in IMAGE_EXTENSIONS:
        candidate = data_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def load_samples(
    data_dir: Path,
    labels_path: Path | None,
    labels_format: str,
) -> list[tuple[Path, str]]:
    """Return (image_path, label) samples."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise ValueError(f"data directory not found: {data_dir}")

    if labels_format == "auto":
        labels_path = labels_path or data_dir / "labels.txt"
        labels_format = "pairs"
        if labels_path.is_file():
            first = next((ln for ln in labels_path.read_text(encoding="utf-8").splitlines() if ln.strip()), "")
            first_token = first.split("\t")[0].split(" ", 1)[0].strip()
            if not (_find_image(data_dir, first_token) or (data_dir / first_token).is_file()):
                labels_format = "baidu"
        else:
            labels_format = "baidu"

    if labels_format == "pairs":
        labels_path = labels_path or data_dir / "labels.txt"
        if not labels_path.is_file():
            raise ValueError(f"labels file not found: {labels_path}")
        samples: list[tuple[Path, str]] = []
        for raw in labels_path.read_text(encoding="utf-8").splitlines():
            line = raw.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            if "\t" in line:
                image_ref, label = line.split("\t", 1)
            else:
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
                image_ref, label = parts
            image_ref = image_ref.strip()
            image_path = (data_dir / image_ref)
            if not image_path.is_file():
                found = _find_image(data_dir, image_ref)
                if found is None:
                    print(f"warning: image not found, skipping: {image_ref}", file=sys.stderr)
                    continue
                image_path = found
            samples.append((image_path, label.strip()))
        return samples

    if labels_format == "baidu":
        labels_path = labels_path or data_dir / "labels.txt"
        if not labels_path.is_file():
            raise ValueError(f"labels file not found: {labels_path}")
        labels = [
            line.split()[0]
            for line in labels_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        samples = []
        for index, label in enumerate(labels):
            image_path = _find_image(data_dir, str(index))
            if image_path is None:
                print(f"warning: image {index} not found, skipping", file=sys.stderr)
                continue
            samples.append((image_path, label))
        return samples

    raise ValueError(f"unknown labels format: {labels_format}")


def _read_grayscale(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return image


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def train(
    data_dir: Path,
    output_dir: Path,
    *,
    labels_path: Path | None = None,
    labels_format: str = "auto",
    charset: str = DEFAULT_CHARSET,
    charset_from_data: bool = False,
    image_height: int = IMAGE_HEIGHT,
    image_width: int = IMAGE_WIDTH,
    max_stepsize: int = MAX_STEPSIZE,
    num_hidden: int = NUM_HIDDEN,
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    validation_split: float = 0.2,
    seed: int = 42,
    note: str = DEFAULT_NOTE,
    max_samples: int | None = None,
) -> dict[str, Any]:
    try:
        import tensorflow as tf
    except ImportError as error:  # pragma: no cover - depends on optional packages
        raise SystemExit(
            "Training requires TensorFlow: pip install -r requirements-ocr-tf.txt"
        ) from error

    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not 0.0 <= validation_split < 1.0:
        raise ValueError("validation_split must be in [0, 1)")

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    samples = load_samples(Path(data_dir), labels_path, labels_format)
    if max_samples is not None:
        samples = samples[:max_samples]
    if not samples:
        raise ValueError(f"no labelled samples found in {data_dir}")

    if charset_from_data:
        symbols = sorted({ch for _, label in samples for ch in label})
        charset = "".join(symbols)
    symbols, encode_maps, decode_maps, num_classes = build_charset(charset)

    # keep only samples whose label is non-empty, in-charset and CTC-feasible
    kept: list[tuple[Path, str, list[int]]] = []
    skipped_unknown = 0
    skipped_length = 0
    for image_path, label in samples:
        try:
            encoded = [encode_maps[c] for c in label]
        except KeyError:
            skipped_unknown += 1
            continue
        if not encoded:
            skipped_unknown += 1
            continue
        if len(encoded) > max_stepsize:
            skipped_length += 1
            continue
        kept.append((image_path, label, encoded))
    if not kept:
        raise ValueError(
            "no usable samples after filtering "
            f"(skipped_unknown_charset={skipped_unknown}, skipped_too_long={skipped_length})"
        )
    if skipped_unknown:
        print(f"warning: skipped {skipped_unknown} samples with out-of-charset/empty labels", file=sys.stderr)
    if skipped_length:
        print(f"warning: skipped {skipped_length} samples longer than max_stepsize", file=sys.stderr)

    # decode images once (original resizes to 60x240 grayscale /255)
    images: list[np.ndarray] = []
    encoded_labels: list[list[int]] = []
    reference_texts: list[str] = []
    for image_path, label, encoded in kept:
        image = _read_grayscale(image_path)
        if image is None:
            print(f"warning: cannot decode image, skipping: {image_path}", file=sys.stderr)
            continue
        prepared = prepare_image(image, image_height, image_width)[0, ..., 0]
        images.append(prepared)
        encoded_labels.append(encoded)
        reference_texts.append(label)
    if not images:
        raise ValueError("no decodable images in dataset")

    x = np.stack(images).astype(np.float32)  # [N, H, W]
    x = x.reshape(len(images), image_height, image_width, 1)

    order = list(range(len(images)))
    random.shuffle(order)
    val_count = int(len(order) * validation_split)
    val_idx = order[:val_count]
    train_idx = [i for i in order[val_count:]]  # always keep something to train on
    if not train_idx:
        train_idx, val_idx = order, []

    model = build_cnn_rnn_ctc_model(
        image_height=image_height,
        image_width=image_width,
        num_classes=num_classes,
        max_stepsize=max_stepsize,
        num_hidden=num_hidden,
        filters=DEFAULT_FILTERS,
    )
    timesteps = int(model.output_shape[1])
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    @tf.function
    def train_step(batch_x: Any, labels_dense: Any, label_length: Any, logit_length: Any) -> Any:
        with tf.GradientTape() as tape:
            logits = model(batch_x, training=True)  # [B, T, C]
            logits = tf.transpose(logits, (1, 0, 2))  # [T, B, C]
            loss = ctc_loss_from_logits(
                labels_dense, logits, logit_length, tf=tf, blank_index=0, label_length=label_length
            )
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    def run_batches(indices: list[int], *, training: bool) -> float:
        total = 0.0
        count = 0
        step = max(1, batch_size)
        ordered = list(indices)
        if training:
            random.shuffle(ordered)
        for start in range(0, len(ordered), step):
            batch_idx = ordered[start : start + step]
            batch_x = x[batch_idx]
            batch_labels = [encoded_labels[i] for i in batch_idx]
            labels_dense = tf.constant(dense_label_tensor(batch_labels, pad_int=-1), dtype=tf.int32)
            label_length = tf.constant([len(lab) for lab in batch_labels], dtype=tf.int32)
            bsz = len(batch_idx)
            logit_length = tf.constant([timesteps] * bsz, dtype=tf.int32)
            if training:
                loss = train_step(batch_x, labels_dense, label_length, logit_length)
            else:
                logits = model(batch_x, training=False)
                logits_tb = tf.transpose(logits, (1, 0, 2))
                loss = ctc_loss_from_logits(
                    labels_dense, logits_tb, logit_length, tf=tf, blank_index=0, label_length=label_length
                )
            total += float(loss) * bsz
            count += bsz
        return total / max(1, count)

    def evaluate_cer(indices: list[int]) -> float:
        if not indices:
            return 0.0
        step = max(1, batch_size)
        scores: list[float] = []
        for start in range(0, len(indices), step):
            batch_idx = indices[start : start + step]
            batch_x = x[batch_idx]
            logits = model(batch_x, training=False).numpy()
            for row, i in zip(logits, batch_idx):
                hypothesis = ids_to_text(ctc_beam_search_decode(row), decode_maps, blank_index=0)
                scores.append(character_error_rate(reference_texts[i], hypothesis))
        return round(sum(scores) / max(1, len(scores)), 4)

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        train_loss = run_batches(train_idx, training=True)
        val_loss = run_batches(val_idx, training=False) if val_idx else 0.0
        val_cer = evaluate_cer(val_idx) if val_idx else 0.0
        train_cer = evaluate_cer(train_idx)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "train_cer": train_cer,
                "val_cer": val_cer,
            }
        )
        print(
            f"epoch {epoch:03d}/{epochs} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} train_cer={train_cer:.4f} val_cer={val_cer:.4f}"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir / "model.keras")

    charset_payload = {
        "charset": "".join(symbols),
        "num_classes": num_classes,
        "blank_index": 0,
        "blank_token": "",
        "encode_maps": encode_maps,
        "decode_maps": {str(k): v for k, v in decode_maps.items()},
    }
    (output_dir / "charset.json").write_text(
        json.dumps(charset_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    final = history[-1] if history else {}
    metadata: dict[str, Any] = {
        "name": "cnn-rnn-ctc-ocr",
        "version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "method": "cnn-rnn-ctc-tensorflow",
        "architecture": {
            "name": "cnn-rnn-ctc",
            "source": "mesolitica/NLP-Models-Tensorflow ocr/1.cnn-rnn-ctc.ipynb",
            "conv_filters": list(DEFAULT_FILTERS[:-1]) + [max_stepsize],
            "num_hidden": num_hidden,
            "num_lstm_layers": 2,
            "image_height": image_height,
            "image_width": image_width,
            "image_channel": 1,
            "max_stepsize": timesteps,
            "ctc_blank_index": 0,
        },
        "charset": "".join(symbols),
        "num_classes": num_classes,
        "dataset": {
            "data_dir": str(Path(data_dir)),
            "num_samples": len(images),
            "train": len(train_idx),
            "validation": len(val_idx),
            "skipped_out_of_charset_or_empty": skipped_unknown,
            "skipped_too_long": skipped_length,
        },
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "validation_split": validation_split,
        },
        "metrics": {
            "train_loss": final.get("train_loss"),
            "val_loss": final.get("val_loss"),
            "train_cer": final.get("train_cer"),
            "val_cer": final.get("val_cer"),
        },
        "history": history,
        "note": note,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing images + labels")
    parser.add_argument("--labels", type=Path, default=None, help="Labels file (default: <data-dir>/labels.txt)")
    parser.add_argument("--labels-format", choices=("auto", "baidu", "pairs"), default="auto")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Artifact directory (gitignored)")
    parser.add_argument("--charset", default=DEFAULT_CHARSET, help=f"Symbol set (default {DEFAULT_CHARSET!r})")
    parser.add_argument("--charset-from-data", action="store_true", help="Derive charset from dataset labels")
    parser.add_argument("--image-height", type=int, default=IMAGE_HEIGHT)
    parser.add_argument("--image-width", type=int, default=IMAGE_WIDTH)
    parser.add_argument("--max-stepsize", type=int, default=MAX_STEPSIZE)
    parser.add_argument("--num-hidden", type=int, default=NUM_HIDDEN)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--note", default=DEFAULT_NOTE, help="Provenance note written to the metrics card")
    args = parser.parse_args(argv)

    train(
        args.data_dir,
        args.output,
        labels_path=args.labels,
        labels_format=args.labels_format,
        charset=args.charset,
        charset_from_data=args.charset_from_data,
        image_height=args.image_height,
        image_width=args.image_width,
        max_stepsize=args.max_stepsize,
        num_hidden=args.num_hidden,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        validation_split=args.validation_split,
        seed=args.seed,
        note=args.note,
        max_samples=args.max_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
