"""ResNet34 model construction, backbone freezing, and checkpoint utilities."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34

from alzheimer_mri.config import CLASS_NAMES, TrainConfig


def build_resnet34(num_classes: int = len(CLASS_NAMES), pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """Build a ResNet34 classifier with a dropout + linear head."""
    model = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(model.fc.in_features, num_classes))
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze all layers outside the `fc` classification head."""
    for name, param in model.named_parameters():
        param.requires_grad = True if name.startswith("fc.") else trainable


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return `(total_parameters, trainable_parameters)`."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def resolve_device(requested: str = "auto") -> torch.device:
    """Select execution device (`'auto'`, `'cuda'`, or `'cpu'`)."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def amp_dtype_for(device: torch.device) -> torch.dtype | None:
    """Return `bfloat16` (preferred on Ampere+) or `float16` on CUDA, else `None`."""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def save_checkpoint(
    path: Path, model: nn.Module, config: TrainConfig, epoch: int, val_acc: float, val_loss: float,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> None:
    """Persist ResNet34 weights and inference metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()}
    torch.save({
        "arch": "resnet34", "state_dict": model.state_dict(), "class_names": list(class_names),
        "img_size": config.img_size, "dropout": config.dropout, "epoch": epoch,
        "val_acc": float(val_acc), "val_loss": float(val_loss), "config": cfg_dict,
    }, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Restore a trained ResNet34 model and metadata from disk."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if "state_dict" not in ckpt:
        raise KeyError(f"Checkpoint {path} is missing 'state_dict'.")
    classes = tuple(ckpt.get("class_names", CLASS_NAMES))
    model = build_resnet34(num_classes=len(classes), pretrained=False, dropout=float(ckpt.get("dropout", 0.3)))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
