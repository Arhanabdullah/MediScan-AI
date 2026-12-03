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
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.services.ml.handwriting_cnn import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MEAN,
    DEFAULT_STD,
    SUPPORTED_ARCHITECTURES,
    create_model,
    freeze_backbone,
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
    for name, items in splits.items():
        if not items:
            raise ValueError(f"Missing '{name}' split in {manifest_path}")

    train_labels = sorted({str(item["label"]) for item in splits["train"]})
    class_to_idx = {label: index for index, label in enumerate(train_labels)}
    for name, items in splits.items():
        unknown = sorted({str(item["label"]) for item in items} - set(train_labels))
        if unknown:
            raise ValueError(
                f"Split '{name}' contains labels absent from train: {', '.join(unknown[:5])}"
            )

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
                image = handle.convert("RGB")
            return self.transform(image), class_to_idx[str(sample["label"])]

    augmentation = [
        transforms.RandomAffine(
            degrees=5,
            translate=(0.04, 0.04),
            scale=(0.92, 1.08),
            fill=255,
        ),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.2),
    ]
    normalise = [
        transforms.ToTensor(),
        transforms.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
    ]
    train_transform = transforms.Compose(
        [transforms.Resize((image_size, image_size)), *augmentation, *normalise]
    )
    eval_transform = transforms.Compose(
        [transforms.Resize((image_size, image_size)), *normalise]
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
        weight=torch.tensor(class_weights, dtype=torch.float32, device=resolved_device)
    )

    if freeze_backbone_epochs > 0:
        freeze_backbone(model, arch, trainable=False)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters, lr=lr, weight_decay=weight_decay
    )

    best_state: dict[str, Any] | None = None
    best_validation_f1 = -1.0
    history: list[dict[str, Any]] = []

    def run_epoch(loader: Any, training: bool) -> dict[str, float]:
        model.train(training)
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
        if freeze_backbone_epochs > 0 and epoch == freeze_backbone_epochs + 1:
            freeze_backbone(model, arch, trainable=True)
            trainable_parameters = [
                parameter for parameter in model.parameters() if parameter.requires_grad
            ]
            optimizer = torch.optim.AdamW(
                trainable_parameters, lr=lr, weight_decay=weight_decay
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
            best_state = copy.deepcopy(
                {name: value.detach().cpu() for name, value in model.state_dict().items()}
            )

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
        "training": {
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "freeze_backbone_epochs": freeze_backbone_epochs,
            "device": resolved_device,
            "num_workers": num_workers,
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
