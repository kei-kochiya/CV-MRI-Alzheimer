"""Grad-CAM explainability and fast LUT heatmap rendering for ResNet34."""

from __future__ import annotations

from functools import lru_cache
from typing import Self

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn


@lru_cache(maxsize=8)
def _colormap_lut(cmap_name: str) -> np.ndarray:
    """Precompute a 256-entry RGB uint8 lookup table for instant colormap indexing."""
    return (matplotlib.colormaps[cmap_name](np.linspace(0.0, 1.0, 256))[:, :3] * 255.0).astype(np.uint8)


def _normalize_cam(cam: torch.Tensor, target_hw: tuple[int, int]) -> np.ndarray:
    """Upsample `(1, 1, h, w)` CAM tensor to `target_hw` and normalize into `[0, 1]`."""
    upsampled = F.interpolate(cam, size=target_hw, mode="bilinear", align_corners=False)
    arr = np.nan_to_num(upsampled[0, 0].detach().cpu().numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cmin, cmax = float(arr.min()), float(arr.max())
    if cmax > 1e-8 and cmax > cmin:
        return np.clip((arr - cmin) / (cmax - cmin + 1e-8), 0.0, 1.0)
    return np.zeros_like(arr, dtype=np.float32)


def _resnet_linear_head(model: nn.Module) -> nn.Linear | None:
    fc = getattr(model, "fc", None)
    if isinstance(fc, nn.Linear):
        return fc
    if isinstance(fc, nn.Sequential) and len(fc) > 0 and isinstance(fc[-1], nn.Linear):
        return fc[-1]
    return None


class GradCAM:
    """Grad-CAM with a hook-free `inference_mode` fast path for ResNet's `layer4[-1]`."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model
        layer4 = getattr(model, "layer4", None)
        default_layer = layer4[-1] if isinstance(layer4, nn.Sequential) and len(layer4) > 0 else None
        self.target_layer = default_layer if target_layer is None else target_layer
        if self.target_layer is None:
            raise ValueError("Could not resolve a target convolutional layer for Grad-CAM.")
        resnet_attrs = ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc")
        self._fast_path = (
            default_layer is not None
            and self.target_layer is default_layer
            and _resnet_linear_head(model) is not None
            and all(hasattr(model, attr) for attr in resnet_attrs)
        )

    def close(self) -> None:
        """Retained for context-manager compatibility."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, torch.Tensor]:
        """Return a normalized `[H, W]` heatmap in `[0, 1]` and logits for a `(1, C, H, W)` input."""
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError(f"GradCAM expects shape (1, C, H, W), got {tuple(input_tensor.shape)}")
        was_training = self.model.training
        self.model.eval()
        try:
            if self._fast_path:
                m = self.model
                with torch.inference_mode():
                    feat = m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(input_tensor))))))))
                    logits = m.fc(torch.flatten(m.avgpool(feat), 1))
                    idx = int(logits.argmax(dim=1).item()) if class_idx is None else int(class_idx)
                    linear = _resnet_linear_head(m)
                    assert linear is not None
                    cam = F.relu((linear.weight[idx].view(1, -1, 1, 1) * feat).sum(dim=1, keepdim=True))
                    return _normalize_cam(cam, input_tensor.shape[-2:]), logits

            captured: list[torch.Tensor] = []
            handle = self.target_layer.register_forward_hook(lambda _mod, _inp, out: captured.append(out))
            try:
                with torch.enable_grad():
                    logits = self.model(input_tensor)
                    act = captured[0]
                    idx = int(logits.argmax(dim=1).item()) if class_idx is None else int(class_idx)
                    grads = torch.autograd.grad(logits[:, idx].sum(), act)[0]
                cam = F.relu((grads.detach().mean(dim=(2, 3), keepdim=True) * act.detach()).sum(dim=1, keepdim=True))
                return _normalize_cam(cam, input_tensor.shape[-2:]), logits.detach()
            finally:
                handle.remove()
        finally:
            self.model.train(was_training)


def colorize_heatmap(heatmap: np.ndarray, size: tuple[int, int], cmap_name: str = "turbo") -> Image.Image:
    """Resize a `[0, 1]` heatmap to `size` and colorize via cached 256-entry RGB LUT."""
    mask_u8 = (np.clip(np.nan_to_num(heatmap, nan=0.0), 0.0, 1.0) * 255.0).astype(np.uint8)
    resized = Image.fromarray(mask_u8, mode="L").resize(size, resample=Image.Resampling.BILINEAR)
    return Image.fromarray(_colormap_lut(cmap_name)[np.asarray(resized)], mode="RGB")


def render_overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.42, cmap_name: str = "turbo") -> Image.Image:
    """Blend a `[0, 1]` heatmap over an RGB image with `alpha` clamped to `[0, 1]`."""
    alpha = float(min(max(alpha, 0.0), 1.0))
    base = image.convert("RGB")
    if alpha == 0.0:
        return base
    colored = colorize_heatmap(heatmap, base.size, cmap_name=cmap_name)
    if alpha == 1.0:
        return colored
    blended = (1.0 - alpha) * np.asarray(base, dtype=np.float32) + alpha * np.asarray(colored, dtype=np.float32)
    return Image.fromarray(np.clip(blended, 0.0, 255.0).astype(np.uint8), mode="RGB")
