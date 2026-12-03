"""Train a transfer-learning CNN for handwritten medicine word crops.

This is the optional Phase H2 counterpart to ``train_handwriting_matcher.py``.
It consumes the same manifest format (``image``, ``label``, ``split``), fine-tunes
a torchvision ImageNet backbone and writes a gitignored ``.pt`` checkpoint plus a
JSON metrics card. The default runtime classifier remains HOG + logistic
regression until the CNN has been evaluated and explicitly enabled.

Example (from backend/):
    py -m pip install -r requirements-vision.txt
    py scripts/train_handwriting_cnn.py --data data/handwriting/rxhand_manifest_min20.json --note "RxHand word crops only; not clinical validation."
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.services.ml.handwriting_cnn import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MEAN,
    DEFAULT_PAD_VALUE,
    DEFAULT_PREPROCESS,
    DEFAULT_STD,
    SUPPORTED_ARCHITECTURES,
    create_model,
    freeze_backbone,
    get_classifier_head,
    letterbox_image,
    resolve_device,
)
from scripts.prepare_rxhand_dataset import load_background_rows

try:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
except ImportError as error:  # pragma: no cover - scikit-learn is a default dependency
    raise SystemExit("Training requires scikit-learn: pip install -r requirements.txt") from error

CONFIG = settings.handwriting
TORCH_CONFIG: dict[str, Any] = dict((CONFIG.get("classifier") or {}).get("torch") or {})
DEFAULT_NOTE = (
    "Transfer-learning word-crop classifier. Not a full-prescription or clinical accuracy claim."
)
DEFAULT_BACKBONE_LR_SCALE = 0.1
DEFAULT_PATIENCE = 4


def _load_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples") if isinstance(payload, dict) else payload
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"No samples found in {path}")
    return (payload if isinstance(payload, dict) else {}), samples


def _metrics(y_true: list[int], y_pred: list[int], class_count: int) -> dict[str, float]:
    labels = list(range(class_count))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def _collect_logits(model: Any, loader: Any, device: str, torch: Any) -> tuple[Any, Any] | None:
    """Collect logits and targets from one split for calibration."""
    chunks: list[Any] = []
    targets: list[Any] = []
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            chunks.append(model(images.to(device, non_blocking=True)).detach().cpu())
            targets.append(labels.detach().cpu())
    if not chunks:
        return None
    return torch.cat(chunks), torch.cat(targets)


def _fit_temperature(logits: Any, targets: Any, torch: Any) -> float:
    """Fit one positive temperature by minimising validation cross-entropy."""
    if logits is None or targets is None or logits.numel() == 0:
        return 1.0
    temperature = torch.nn.Parameter(torch.ones(1, dtype=logits.dtype))
    optimizer = torch.optim.LBFGS([temperature], lr=0.1, max_iter=50)
    logits = logits.detach().float()
    targets = targets.detach().long()

    def closure() -> Any:
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(
            logits / temperature.clamp_min(1e-3), targets
        )
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
    except RuntimeError:
        return 1.0
    value = float(temperature.detach().clamp_min(1e-3).cpu().item())
    return round(value, 4) if np.isfinite(value) else 1.0


def _as_rgb_array(image: Any) -> np.ndarray:
    """Return an HxWx3 uint8 RGB array from a PIL image or OpenCV array."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 4:
        array = array[:, :, :3]
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Unsupported training image shape: {array.shape}")
    return np.ascontiguousarray(array.astype(np.uint8))


class PrescriptionAugment:
    """Augment a word crop like a segment of a photographed prescription.

    The transform pads the crop, draws occasional neighbouring-word fragments and
    ruled lines, then takes a random crop that can include those slivers. Mild
    brightness/contrast jitter, blur and perspective complete the simulation.
    The following letterbox step preserves the crop's aspect ratio.
    """

    def __init__(
        self,
        sliver_probability: float = 0.35,
        ruled_line_probability: float = 0.25,
        perspective_probability: float = 0.20,
    ) -> None:
        self.sliver_probability = float(sliver_probability)
        self.ruled_line_probability = float(ruled_line_probability)
        self.perspective_probability = float(perspective_probability)

    @staticmethod
    def _draw_stroke(
        canvas: np.ndarray, side: str, rng: np.random.Generator
    ) -> None:
        height, width = canvas.shape[:2]
        margin = max(4, width // 10)
        if side == "left":
            start_x = int(rng.integers(0, max(1, margin)))
        else:
            start_x = int(rng.integers(max(1, width - margin), width))
        start_y = int(rng.integers(0, max(1, height)))
        points = []
        x, y = start_x, start_y
        for _ in range(int(rng.integers(2, 5))):
            x = int(np.clip(x + rng.integers(-6, 7), 0, width - 1))
            y = int(np.clip(y + rng.integers(-10, 11), 0, height - 1))
            points.append((x, y))
        if len(points) >= 2:
            colour = int(rng.integers(20, 90))
            thickness = int(rng.integers(1, 4))
            cv2.polylines(
                canvas,
                [np.asarray(points, dtype=np.int32)],
                False,
                (colour, colour, colour),
                thickness,
                cv2.LINE_AA,
            )

    def __call__(self, image: Any) -> np.ndarray:
        rng = np.random.default_rng()
        rgb = _as_rgb_array(image)
        height, width = rgb.shape[:2]

        top = int(rng.integers(0, max(1, int(height * 0.08)) + 1))
        bottom = int(rng.integers(0, max(1, int(height * 0.08)) + 1))
        left = int(rng.integers(0, max(1, int(width * 0.25)) + 1))
        right = int(rng.integers(0, max(1, int(width * 0.25)) + 1))
        canvas = np.full(
            (height + top + bottom, width + left + right, 3),
            255,
            dtype=np.uint8,
        )
        canvas[top : top + height, left : left + width] = rgb

        for side in ("left", "right"):
            if rng.random() < self.sliver_probability:
                self._draw_stroke(canvas, side, rng)

        canvas_height, canvas_width = canvas.shape[:2]
        if rng.random() < self.ruled_line_probability:
            line_y = int(
                rng.choice(
                    [
                        int(rng.integers(0, max(1, canvas_height // 3))),
                        int(rng.integers(max(1, 2 * canvas_height // 3), canvas_height)),
                    ]
                )
            )
            grey = int(rng.integers(90, 190))
            cv2.line(
                canvas,
                (0, line_y),
                (canvas_width - 1, line_y),
                (grey, grey, grey),
                int(rng.integers(1, 3)),
                cv2.LINE_AA,
            )
        if rng.random() < self.ruled_line_probability / 2:
            margin_x = int(rng.integers(2, max(3, canvas_width // 12)))
            cv2.line(
                canvas,
                (margin_x, 0),
                (margin_x, canvas_height - 1),
                (140, 140, 140),
                1,
                cv2.LINE_AA,
            )

        minimum_width = max(2, int(width * 0.85))
        minimum_height = max(2, int(height * 0.85))
        crop_width = int(
            rng.integers(minimum_width, max(minimum_width, canvas_width) + 1)
        )
        crop_height = int(
            rng.integers(minimum_height, max(minimum_height, canvas_height) + 1)
        )
        crop_width = min(crop_width, canvas_width)
        crop_height = min(crop_height, canvas_height)
        x0 = int(rng.integers(0, max(1, canvas_width - crop_width + 1)))
        y0 = int(rng.integers(0, max(1, canvas_height - crop_height + 1)))
        cropped = canvas[y0 : y0 + crop_height, x0 : x0 + crop_width]

        alpha = float(rng.uniform(0.82, 1.18))
        beta = float(rng.uniform(-22.0, 22.0))
        adjusted = np.clip(
            cropped.astype(np.float32) * alpha + beta, 0, 255
        ).astype(np.uint8)
        if rng.random() < 0.30:
            adjusted = cv2.GaussianBlur(
                adjusted, (3, 3), float(rng.uniform(0.1, 1.1))
            )

        if rng.random() < self.perspective_probability:
            height, width = adjusted.shape[:2]
            jitter = max(1, int(min(height, width) * 0.035))
            source = np.float32(
                [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
            )
            destination = source + rng.integers(
                -jitter, jitter + 1, size=source.shape
            ).astype(np.float32)
            matrix = cv2.getPerspectiveTransform(source, destination)
            adjusted = cv2.warpPerspective(
                adjusted,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
        return adjusted


class Letterbox:
    """Aspect-ratio-preserving preprocessing shared with inference."""

    def __init__(self, image_size: int, pad_value: int = DEFAULT_PAD_VALUE) -> None:
        self.image_size = int(image_size)
        self.pad_value = int(pad_value)

    def __call__(self, image: Any) -> np.ndarray:
        return letterbox_image(
            _as_rgb_array(image),
            self.image_size,
            self.pad_value,
            input_bgr=False,
        )


def _set_batchnorm_eval(model: Any) -> None:
    """Keep BatchNorm running statistics frozen while the backbone is frozen."""
    for module in model.modules():
        if isinstance(module, torch_batchnorm_types()):  # type: ignore[arg-type]
            module.eval()


def torch_batchnorm_types() -> tuple[type, ...]:
    """Return BatchNorm classes without importing torch at module import time."""
    try:
        import torch
    except ImportError:  # pragma: no cover - training requires torch
        return ()
    return tuple(
        value
        for name, value in vars(torch.nn.modules.batchnorm).items()
        if name.startswith("_") is False
        and isinstance(value, type)
        and issubclass(value, torch.nn.modules.batchnorm._BatchNorm)
    )


def _cosine_factor(epoch: int, epochs: int) -> float:
    if epochs <= 1:
        return 1.0
    progress = min(1.0, max(0.0, (epoch - 1) / float(epochs - 1)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _parameter_groups(model: Any) -> tuple[list[Any], list[Any]]:
    head = get_classifier_head(model)
    head_ids = {id(parameter) for parameter in head.parameters()} if head is not None else set()
    head_parameters = [
        parameter for parameter in model.parameters() if id(parameter) in head_ids
    ]
    backbone_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in head_ids
    ]
    return head_parameters, backbone_parameters


def _apply_learning_rates(
    optimizer: Any,
    epoch: int,
    epochs: int,
    lr: float,
    backbone_lr_scale: float,
) -> None:
    factor = _cosine_factor(epoch, epochs)
    for group in optimizer.param_groups:
        base = (
            lr
            if group.get("name") == "head"
            else lr * float(backbone_lr_scale)
        )
        group["lr"] = base * factor


def train(
    manifest_path: Path,
    artifact_path: Path,
    metadata_path: Path,
    *,
    arch: str = "resnet18",
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    epochs: int = 15,
    lr: float = 0.001,
    weight_decay: float = 0.0001,
    freeze_backbone_epochs: int = 3,
    backbone_lr_scale: float = DEFAULT_BACKBONE_LR_SCALE,
    patience: int = DEFAULT_PATIENCE,
    label_smoothing: float = 0.05,
    device: str = "auto",
    num_workers: int = 0,
    seed: int = 42,
    pretrained: bool = True,
    note: str = DEFAULT_NOTE,
    include_background: Path | None = None,
) -> dict[str, Any]:
    try:
        import torch
        from PIL import Image
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms
    except ImportError as error:  # pragma: no cover - depends on optional packages
        raise SystemExit(
            "CNN training requires PyTorch/torchvision: "
            "pip install -r requirements-vision.txt"
        ) from error

    if arch not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported architecture: {arch}")
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if lr <= 0:
        raise ValueError("lr must be > 0")
    if not 0 < backbone_lr_scale <= 1:
        raise ValueError("backbone_lr_scale must be in (0, 1]")
    if patience < 1:
        raise ValueError("patience must be >= 1")
    if not 0 <= label_smoothing < 1:
        raise ValueError("label_smoothing must be in [0, 1)")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    payload, samples = _load_manifest(manifest_path)
    data_dir = manifest_path.parent
    background_count = 0
    if include_background is not None:
        background_rows = load_background_rows(include_background)
        background_count = len(background_rows)
        rng = random.Random(seed + 1)
        rng.shuffle(background_rows)
        n_test = max(1, int(background_count * 0.15)) if background_count >= 3 else 0
        n_validation = max(1, int(background_count * 0.15)) if background_count >= 3 else 0
        for index, row in enumerate(background_rows):
            if index < n_test:
                split = "test"
            elif index < n_test + n_validation:
                split = "validation"
            else:
                split = "train"
            samples.append({**row, "split": split})
    splits = {
        name: [item for item in samples if item.get("split") == name]
        for name in ("train", "validation", "test")
    }
    missing_splits = [name for name, items in splits.items() if not items]
    if missing_splits:
        raise ValueError(
            f"Manifest {manifest_path} is missing data for split(s): "
            f"{', '.join(missing_splits)}. Each of train, validation and test "
            "must contain at least one sample; regenerate the manifest with "
            "scripts/prepare_rxhand_dataset.py."
        )

    train_labels = sorted({str(item["label"]) for item in splits["train"]})
    class_to_idx = {label: index for index, label in enumerate(train_labels)}
    for name in ("validation", "test"):
        unknown = sorted(
            {str(item["label"]) for item in splits[name]} - set(train_labels)
        )
        if unknown:
            raise ValueError(
                f"Split '{name}' contains labels that never appear in train: "
                f"{', '.join(unknown[:8])}"
                + (" ..." if len(unknown) > 8 else "")
                + ". Move some images for these labels into train or raise "
                "--min-count so unstable classes are dropped."
            )

    print("Per-split class counts:")
    for name in ("train", "validation", "test"):
        counts = Counter(str(item["label"]) for item in splits[name])
        detail = ", ".join(
            f"{label}={counts.get(label, 0)}" for label in train_labels
        )
        print(f"  {name}: {len(splits[name])} samples ({detail})")

    class WordDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]], transform: Any) -> None:
            self.items = items
            self.transform = transform

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int) -> tuple[Any, int]:
            sample = self.items[index]
            path = data_dir / str(sample["image"])
            with Image.open(path) as handle:
                image = np.asarray(handle.convert("RGB"), dtype=np.uint8)
            return self.transform(image), class_to_idx[str(sample["label"])]

    normalise = [
        transforms.ToTensor(),
        transforms.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
    ]
    train_transform = transforms.Compose(
        [
            PrescriptionAugment(),
            Letterbox(image_size, DEFAULT_PAD_VALUE),
            *normalise,
        ]
    )
    eval_transform = transforms.Compose(
        [Letterbox(image_size, DEFAULT_PAD_VALUE), *normalise]
    )

    datasets = {
        "train": WordDataset(splits["train"], train_transform),
        "validation": WordDataset(splits["validation"], eval_transform),
        "test": WordDataset(splits["test"], eval_transform),
    }
    resolved_device = resolve_device(device, torch)
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=max(0, num_workers),
            pin_memory=resolved_device == "cuda",
        )
        for name, dataset in datasets.items()
    }

    model = create_model(arch, len(train_labels), pretrained=pretrained)
    model.to(resolved_device)

    counts = np.bincount(
        [class_to_idx[str(item["label"])] for item in splits["train"]],
        minlength=len(train_labels),
    ).astype(np.float64)
    class_weights = len(splits["train"]) / np.maximum(counts, 1.0) / len(train_labels)
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=resolved_device),
        label_smoothing=float(label_smoothing),
    )

    backbone_frozen = freeze_backbone_epochs > 0
    if backbone_frozen:
        freeze_backbone(model, arch, trainable=False)
    head_parameters, backbone_parameters = _parameter_groups(model)
    optimizer_groups: list[dict[str, Any]] = [
        {
            "params": head_parameters,
            "lr": lr,
            "weight_decay": weight_decay,
            "name": "head",
        }
    ]
    if not backbone_frozen:
        optimizer_groups.append(
            {
                "params": backbone_parameters,
                "lr": lr * backbone_lr_scale,
                "weight_decay": weight_decay,
                "name": "backbone",
            }
        )
    optimizer = torch.optim.AdamW(optimizer_groups)

    best_state: dict[str, Any] | None = None
    best_validation_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    def run_epoch(loader: Any, training: bool) -> dict[str, float]:
        model.train(training)
        if training and backbone_frozen:
            # Frozen BatchNorm layers must not update running statistics.
            _set_batchnorm_eval(model)
        total_loss = 0.0
        total = 0
        expected: list[int] = []
        predicted: list[int] = []
        for images, targets in loader:
            images = images.to(resolved_device, non_blocking=True)
            targets = targets.to(resolved_device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                logits = model(images)
                loss = criterion(logits, targets)
                if training:
                    loss.backward()
                    optimizer.step()
            total_loss += float(loss.detach()) * targets.size(0)
            total += targets.size(0)
            expected.extend(int(value) for value in targets.detach().cpu().tolist())
            predicted.extend(int(value) for value in logits.argmax(dim=1).detach().cpu().tolist())
        result = _metrics(expected, predicted, len(train_labels))
        result["loss"] = round(total_loss / max(1, total), 4)
        return result

    for epoch in range(1, epochs + 1):
        if backbone_frozen and epoch == freeze_backbone_epochs + 1:
            freeze_backbone(model, arch, trainable=True)
            backbone_frozen = False
            # Preserve the existing head optimizer state and add the backbone
            # group instead of recreating the optimizer.
            optimizer.add_param_group(
                {
                    "params": backbone_parameters,
                    "lr": lr * backbone_lr_scale,
                    "weight_decay": weight_decay,
                    "name": "backbone",
                }
            )
            print(
                f"epoch {epoch:03d}: unfroze backbone "
                f"(lr={lr * backbone_lr_scale:.6g})"
            )
        _apply_learning_rates(
            optimizer, epoch, epochs, lr, backbone_lr_scale
        )

        train_result = run_epoch(loaders["train"], training=True)
        validation_result = run_epoch(loaders["validation"], training=False)
        history.append(
            {
                "epoch": epoch,
                "train": train_result,
                "validation": validation_result,
            }
        )
        print(
            f"epoch {epoch:03d}/{epochs} "
            f"train_loss={train_result['loss']:.4f} "
            f"val_loss={validation_result['loss']:.4f} "
            f"val_f1={validation_result['f1']:.4f}"
        )
        if validation_result["f1"] > best_validation_f1:
            best_validation_f1 = validation_result["f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = copy.deepcopy(
                {name: value.detach().cpu() for name, value in model.state_dict().items()}
            )
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print(
                f"early stop at epoch {epoch:03d}: validation macro-F1 did not "
                f"improve for {patience} epoch(s)"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    calibration = _collect_logits(model, loaders["validation"], resolved_device, torch)
    temperature = (
        _fit_temperature(calibration[0], calibration[1], torch)
        if calibration is not None
        else 1.0
    )
    print(f"temperature={temperature:.4f}")

    evaluated = {
        name: run_epoch(loaders[name], training=False)
        for name in ("train", "validation", "test")
    }
    metrics = {
        name: {key: value for key, value in values.items() if key != "loss"}
        for name, values in evaluated.items()
    }
    metrics["train"]["loss"] = evaluated["train"]["loss"]
    metrics["validation"]["loss"] = evaluated["validation"]["loss"]
    metrics["test"]["loss"] = evaluated["test"]["loss"]

    version = "1.0.0"
    trained_at = datetime.now(timezone.utc).isoformat()
    preprocessing = {
        "method": DEFAULT_PREPROCESS,
        "image_size": image_size,
        "mean": list(DEFAULT_MEAN),
        "std": list(DEFAULT_STD),
        "pad_value": DEFAULT_PAD_VALUE,
        "augmentation": {
            "neighbour_slivers": 0.35,
            "ruled_lines": 0.25,
            "perspective": 0.20,
            "photometric_jitter": 0.30,
        },
    }
    metadata: dict[str, Any] = {
        "name": "handwriting-medicine-cnn",
        "version": version,
        "trained_at": trained_at,
        "seed": seed,
        "method": f"torchvision-{arch}-transfer-learning",
        "architecture": arch,
        "pretrained": pretrained,
        "image_size": image_size,
        "labels": train_labels,
        "split_counts": {name: len(items) for name, items in splits.items()},
        "metrics": metrics,
        "preprocessing": preprocessing,
        "training": {
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "freeze_backbone_epochs": freeze_backbone_epochs,
            "backbone_lr_scale": backbone_lr_scale,
            "label_smoothing": label_smoothing,
            "patience": patience,
            "device": resolved_device,
            "num_workers": num_workers,
            "best_epoch": best_epoch,
            "best_validation_f1": round(best_validation_f1, 4),
            "temperature": temperature,
        },
        "history": history,
        "dataset": payload.get("metadata", {}),
        "background_count": background_count,
        "note": note,
    }
    checkpoint = {
        "version": version,
        "trained_at": trained_at,
        "arch": arch,
        "labels": train_labels,
        "class_to_idx": class_to_idx,
        "state_dict": model.state_dict(),
        "image_size": image_size,
        "mean": list(DEFAULT_MEAN),
        "std": list(DEFAULT_STD),
        "preprocessing": preprocessing,
        "temperature": temperature,
        "metrics": metrics,
        "seed": seed,
        "note": note,
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, artifact_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / str(CONFIG.get("manifest", "data/handwriting/samples.json")),
        help="Manifest JSON with image/label/split samples",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / str(TORCH_CONFIG.get("artifact", "data/models/handwriting_cnn.pt")),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Metrics card path (default: artifact path with .json suffix)",
    )
    parser.add_argument("--arch", choices=SUPPORTED_ARCHITECTURES, default=str(TORCH_CONFIG.get("arch", "resnet18")))
    parser.add_argument("--image-size", type=int, default=int(TORCH_CONFIG.get("image_size", DEFAULT_IMAGE_SIZE)))
    parser.add_argument("--batch-size", type=int, default=int(TORCH_CONFIG.get("batch_size", 32)))
    parser.add_argument("--epochs", type=int, default=int(TORCH_CONFIG.get("epochs", 15)))
    parser.add_argument("--lr", type=float, default=float(TORCH_CONFIG.get("lr", 0.001)))
    parser.add_argument(
        "--weight-decay", type=float, default=float(TORCH_CONFIG.get("weight_decay", 0.0001))
    )
    parser.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=int(TORCH_CONFIG.get("freeze_backbone_epochs", 3)),
    )
    parser.add_argument(
        "--backbone-lr-scale",
        type=float,
        default=float(
            TORCH_CONFIG.get("backbone_lr_scale", DEFAULT_BACKBONE_LR_SCALE)
        ),
        help="Backbone learning-rate multiplier relative to the head",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=int(TORCH_CONFIG.get("patience", DEFAULT_PATIENCE)),
        help="Early-stopping patience in epochs on validation macro-F1",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=float(TORCH_CONFIG.get("label_smoothing", 0.05)),
    )
    parser.add_argument("--device", default=str(TORCH_CONFIG.get("device", "auto")))
    parser.add_argument("--num-workers", type=int, default=int(TORCH_CONFIG.get("num_workers", 0)))
    parser.add_argument("--seed", type=int, default=int(CONFIG.get("seed", 42)))
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Do not download/load ImageNet weights (train from scratch)",
    )
    parser.add_argument("--note", default=DEFAULT_NOTE, help="Provenance note written to the metrics card.")
    parser.add_argument(
        "--include-background",
        type=Path,
        default=None,
        metavar="DIR",
        help="Add sorted crop images from DIR as the __background__ class",
    )
    args = parser.parse_args(argv)

    metadata_path = args.metadata or args.artifact.with_suffix(".json")
    train(
        args.data,
        args.artifact,
        metadata_path,
        arch=args.arch,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        freeze_backbone_epochs=args.freeze_backbone_epochs,
        backbone_lr_scale=args.backbone_lr_scale,
        patience=args.patience,
        label_smoothing=args.label_smoothing,
        device=args.device,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained=not args.no_pretrained,
        note=args.note,
        include_background=args.include_background,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
