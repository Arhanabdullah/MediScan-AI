"""Optional transfer-learning CNN backend for handwritten word crops.

PyTorch and torchvision are optional training/runtime dependencies. They are
imported lazily so the default lightweight install keeps using the HOG + logistic
regression artefact. The persisted checkpoint contains the architecture, label
mapping, preprocessing constants and the ``state_dict``.
"""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.services.logging import get_logger

logger = get_logger("ml")

SUPPORTED_ARCHITECTURES = (
    "resnet18",
    "resnet34",
    "resnet50",
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "efficientnet_b0",
)
DEFAULT_IMAGE_SIZE = 224
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)

_torch_lock = threading.Lock()
_torch_modules: tuple[Any, Any] | None = None


def _import_torch() -> tuple[Any, Any]:
    """Import torch + torchvision once, raising a clear optional-dependency error."""
    global _torch_modules
    with _torch_lock:
        if _torch_modules is not None:
            return _torch_modules
        if (
            importlib.util.find_spec("torch") is None
            or importlib.util.find_spec("torchvision") is None
        ):
            raise ImportError(
                "PyTorch/torchvision are not installed. "
                "Install the optional vision requirements: pip install -r requirements-vision.txt"
            )
        import torch  # optional dependency - imported only when used
        from torchvision import models  # optional dependency - imported only when used

        _torch_modules = (torch, models)
        return _torch_modules


def torch_available() -> bool:
    try:
        _import_torch()
    except ImportError:
        return False
    return True


def resolve_device(requested: str | None = None, torch: Any | None = None) -> str:
    """Resolve ``auto|cpu|cuda|mps`` to a device string available on this machine."""
    if torch is None:
        torch, _ = _import_torch()
    value = (requested or "auto").lower()
    if value == "auto":
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    if value.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    if value == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            return "cpu"
    return value


def get_classifier_head(model: Any) -> Any | None:
    """Return the final classification layer for a supported torchvision model."""
    if hasattr(model, "fc"):
        return model.fc
    classifier = getattr(model, "classifier", None)
    if classifier is None:
        return None
    if hasattr(classifier, "__getitem__"):
        try:
            return classifier[-1]
        except (IndexError, KeyError, TypeError):
            return None
    return classifier


def freeze_backbone(model: Any, arch: str, trainable: bool = False) -> None:
    """Freeze/unfreeze all parameters while keeping the classifier head trainable."""
    for parameter in model.parameters():
        parameter.requires_grad = bool(trainable)
    head = get_classifier_head(model)
    if head is not None:
        for parameter in head.parameters():
            parameter.requires_grad = True


def replace_classifier_head(
    model: Any,
    num_classes: int,
    torch_module: Any | None = None,
) -> Any:
    """Replace the final layer with a fresh ``num_classes`` linear head."""
    if num_classes < 1:
        raise ValueError("num_classes must be >= 1")
    torch = torch_module or _import_torch()[0]
    head = get_classifier_head(model)
    if head is None or not hasattr(head, "in_features"):
        raise RuntimeError(
            f"Cannot replace the classifier head for {type(model).__name__}"
        )

    new_head = torch.nn.Linear(int(head.in_features), int(num_classes))
    if isinstance(getattr(model, "fc", None), torch.nn.Module):
        model.fc = new_head
        return model

    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, torch.nn.Sequential):
        classifier[-1] = new_head
        return model
    if classifier is not None:
        model.classifier = new_head
        return model
    raise RuntimeError(
        f"Cannot replace the classifier head for {type(model).__name__}"
    )


def create_model(
    arch: str,
    num_classes: int,
    pretrained: bool = False,
) -> Any:
    """Build a torchvision transfer-learning model with a fresh classifier head.

    Pretrained torchvision builders enforce ``num_classes == len(weights.meta
    ['categories'])`` (usually 1000) when ``weights`` is supplied. Transfer
    learning therefore loads the backbone *without* a ``num_classes`` override
    and replaces the final head afterwards. This keeps the ImageNet features and
    gives a randomly initialised head for the target classes.
    """
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture '{arch}'. Choose one of: {', '.join(SUPPORTED_ARCHITECTURES)}"
        )
    torch, models = _import_torch()
    builder = getattr(models, arch, None)
    if builder is None:  # pragma: no cover - guarded by SUPPORTED_ARCHITECTURES
        raise ValueError(f"torchvision has no model named '{arch}'")

    weights = None
    if pretrained:
        get_weights = getattr(models, "get_model_weights", None)
        if get_weights is None:
            # Very old torchvision releases only support the deprecated flag.
            model = builder(pretrained=True)
            return replace_classifier_head(model, num_classes, torch)
        try:
            weights = get_weights(arch).DEFAULT
        except Exception as error:  # network-independent metadata lookup can fail
            raise RuntimeError(
                f"Pretrained weights for '{arch}' are unavailable; pass --no-pretrained."
            ) from error

    try:
        model = builder(weights=weights)
    except TypeError:  # older torchvision signatures
        model = builder(pretrained=weights is not None)
    return replace_classifier_head(model, num_classes, torch)


def image_to_tensor(
    image: np.ndarray,
    image_size: int | tuple[int, int] = DEFAULT_IMAGE_SIZE,
    mean: tuple[float, ...] = DEFAULT_MEAN,
    std: tuple[float, ...] = DEFAULT_STD,
    torch: Any | None = None,
) -> Any:
    """Convert a grayscale/BGR OpenCV crop to a normalised RGB batch tensor."""
    if torch is None:
        torch, _ = _import_torch()
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError("Cannot prepare an empty handwriting image")

    if isinstance(image_size, (list, tuple)):
        width, height = int(image_size[0]), int(image_size[1])
    else:
        width = height = int(image_size)

    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.ndim == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Unsupported handwriting image shape: {image.shape}")

    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    values = resized.astype(np.float32) / 255.0
    values = (values - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return torch.from_numpy(values.transpose(2, 0, 1)).unsqueeze(0)


def _safe_torch_load(path: Path, torch: Any) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # older torch releases do not accept weights_only
        return torch.load(path, map_location="cpu")


class TorchHandwritingClassifier:
    """Probability adapter exposing the same interface as the sklearn pipeline."""

    def __init__(
        self,
        model: Any,
        labels: list[str],
        config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        torch_module: Any | None = None,
    ) -> None:
        self.torch, _ = _import_torch() if torch_module is None else (torch_module, None)
        self.config = dict(config or {})
        self.metadata = dict(metadata or {})
        self.labels = [str(label) for label in labels]
        self.classes_ = np.asarray(self.labels)
        self.image_size = int(self.config.get("image_size", DEFAULT_IMAGE_SIZE))
        self.mean = tuple(float(value) for value in self.config.get("mean", DEFAULT_MEAN))
        self.std = tuple(float(value) for value in self.config.get("std", DEFAULT_STD))
        self.device = resolve_device(self.config.get("device", "auto"), self.torch)
        self.model = model.to(self.device)
        self.model.eval()

    def available(self) -> bool:
        return self.model is not None and bool(self.labels)

    def predict_proba(self, values: list[np.ndarray]) -> np.ndarray:
        if not self.available():
            return np.zeros((0, len(self.labels)), dtype=np.float32)
        tensors = [
            image_to_tensor(
                image,
                image_size=self.image_size,
                mean=self.mean,
                std=self.std,
                torch=self.torch,
            )
            for image in values
        ]
        if not tensors:
            return np.zeros((0, len(self.labels)), dtype=np.float32)
        batch = self.torch.cat(tensors, dim=0).to(self.device)
        with self.torch.no_grad():
            logits = self.model(batch)
            probabilities = self.torch.softmax(logits, dim=1)
        return probabilities.detach().cpu().numpy()


def load_torch_classifier(artifact: Path, config: dict[str, Any] | None = None) -> Any | None:
    """Load a ``.pt`` checkpoint and return a probability adapter, or ``None``."""
    if not artifact.is_file():
        return None
    if not torch_available():
        logger.warning(
            "handwriting_cnn_unavailable",
            extra={"output_summary": "torch/torchvision missing"},
        )
        return None
    try:
        torch, _ = _import_torch()
        checkpoint = _safe_torch_load(artifact, torch)
        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            raise ValueError("checkpoint must be a mapping containing state_dict")
        arch = str(checkpoint.get("arch", "resnet18"))
        labels = [str(label) for label in checkpoint.get("labels", [])]
        if not labels and isinstance(checkpoint.get("class_to_idx"), dict):
            labels = [
                label
                for label, _ in sorted(
                    checkpoint["class_to_idx"].items(), key=lambda item: int(item[1])
                )
            ]
        if not labels:
            raise ValueError("checkpoint is missing its label mapping")

        model = create_model(arch, len(labels), pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        runtime = {
            "device": (config or {}).get("device", "auto"),
            "image_size": int(checkpoint.get("image_size", DEFAULT_IMAGE_SIZE)),
            "mean": checkpoint.get("mean", DEFAULT_MEAN),
            "std": checkpoint.get("std", DEFAULT_STD),
        }
        return TorchHandwritingClassifier(model, labels, runtime)
    except Exception as error:
        logger.warning("handwriting_cnn_load_failed", extra={"output_summary": str(error)})
        return None
