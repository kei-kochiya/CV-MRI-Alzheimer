"""Polars dataset indexing, stratified splitting, and high-throughput tensor batching."""

from __future__ import annotations

import ctypes
import json
import os
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from alzheimer_mri.config import (
    CLASS_LABELS,
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    VALID_EXTENSIONS,
)


def scan_dataset(data_dir: Path, class_names: Iterable[str] = CLASS_NAMES) -> pl.DataFrame:
    """Scan class folders into a deterministic Polars DataFrame sorted by `rel_path`."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    records = [
        {
            "rel_path": f"{cls}/{entry.name}",
            "abs_path": entry.path,
            "class_name": cls,
            "display_name": CLASS_LABELS.get(cls, cls),
            "label_idx": label_idx,
            "file_bytes": entry.stat().st_size,
        }
        for label_idx, cls in enumerate(class_names)
        if (data_dir / cls).is_dir()
        for entry in os.scandir(data_dir / cls)
        if entry.is_file() and os.path.splitext(entry.name)[1].lower() in VALID_EXTENSIONS
    ]
    if not records:
        raise ValueError(f"No valid MRI images found under {data_dir}")
    return pl.DataFrame(records).sort("rel_path")


def assign_stratified_splits(
    df: pl.DataFrame, train_ratio: float = 0.70, val_ratio: float = 0.15, test_ratio: float = 0.15, seed: int = 42,
) -> pl.DataFrame:
    """Assign deterministic stratified train/val/test splits per class using Polars."""
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(not (0.0 <= r <= 1.0) for r in ratios):
        raise ValueError(f"Each split ratio must lie in [0.0, 1.0], got {ratios}")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios):.6f}")
    if df.is_empty():
        return df.with_columns(pl.lit("", dtype=pl.String).alias("split"))

    shuffled = df.sort("rel_path").sample(fraction=1.0, shuffle=True, seed=seed)
    n_cls = pl.len().over("class_name")
    rank = pl.int_range(pl.len()).over("class_name")
    # Small epsilon offsets IEEE-754 drift (e.g. 100 * 0.29 == 28.999999999999996).
    train_end = (n_cls * train_ratio + 1e-9).floor().clip(0, n_cls).cast(pl.Int64)
    val_end = n_cls if test_ratio == 0.0 else (n_cls * (train_ratio + val_ratio) + 1e-9).floor().clip(0, n_cls).cast(pl.Int64)

    return shuffled.with_columns(
        pl.when(rank < train_end).then(pl.lit("train"))
        .when(rank < val_end).then(pl.lit("val"))
        .otherwise(pl.lit("test"))
        .alias("split")
    ).sort("rel_path")


def build_or_load_manifest(
    data_dir: Path, manifest_path: Path, train_ratio: float = 0.70, val_ratio: float = 0.15,
    test_ratio: float = 0.15, seed: int = 42, force_rebuild: bool = False,
) -> pl.DataFrame:
    """Build or load a Parquet manifest, rebuilding automatically if split parameters changed."""
    manifest_path = Path(manifest_path)
    meta_path = manifest_path.with_suffix(".meta.json")
    expected = {
        "data_dir": str(Path(data_dir).resolve()),
        "train_ratio": train_ratio, "val_ratio": val_ratio, "test_ratio": test_ratio, "seed": seed,
    }
    if manifest_path.is_file() and not force_rebuild:
        meta_ok = not meta_path.is_file() or meta_path.read_text(encoding="utf-8") == json.dumps(expected)
        if meta_ok:
            cached = pl.read_parquet(manifest_path)
            if not cached.is_empty():
                return cached

    manifest_df = assign_stratified_splits(scan_dataset(data_dir), train_ratio, val_ratio, test_ratio, seed)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.write_parquet(manifest_path)
    meta_path.write_text(json.dumps(expected), encoding="utf-8")
    return manifest_df


def summarize_manifest(df: pl.DataFrame) -> pl.DataFrame:
    """Return per-split, per-class counts and mean file sizes via Polars."""
    return (
        df.group_by(["split", "label_idx", "class_name"])
        .agg([pl.len().alias("count"), (pl.col("file_bytes").mean() / 1024.0).round(2).alias("avg_kb")])
        .sort(["split", "label_idx"])
    )


def compute_class_weights(df: pl.DataFrame, num_classes: int = len(CLASS_NAMES)) -> list[float]:
    """Compute balanced inverse-frequency class weights from the training split."""
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")
    counts = (
        df.filter((pl.col("split") == "train") & (pl.col("label_idx") >= 0) & (pl.col("label_idx") < num_classes))
        .group_by("label_idx").agg(pl.len().alias("count"))
    )
    counts_map = dict(zip(counts["label_idx"].to_list(), counts["count"].to_list()))
    total = sum(counts_map.values())
    return [1.0] * num_classes if total == 0 else [total / (num_classes * max(counts_map.get(i, 1), 1)) for i in range(num_classes)]


def get_transforms(img_size: int = 224, is_train: bool = False) -> transforms.Compose:
    """Return torchvision transforms for single-image inference."""
    ops: list[object] = [transforms.Resize((img_size, img_size))]
    if is_train:
        ops.extend([transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(10), transforms.ColorJitter(0.1, 0.1)])
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])
    return transforms.Compose(ops)


def imagenet_stats(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(mean_255, std_255)` broadcast tensors on `device` for uint8 normalization."""
    return (
        torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1) * 255.0,
        torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1) * 255.0,
    )


def _decode_and_resize(path: str, img_size: int) -> torch.Tensor:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (img_size, img_size):
            rgb = rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb, dtype=np.uint8)).permute(2, 0, 1)


def load_split_tensors(split_df: pl.DataFrame, img_size: int = 224, max_samples: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Parallel-decode a split into `(N, 3, img_size, img_size)` uint8 images and `int64` labels."""
    if max_samples is not None:
        split_df = split_df.head(max_samples)
    paths = split_df["abs_path"].to_list()
    labels = torch.tensor(split_df["label_idx"].to_list(), dtype=torch.long)
    if not paths:
        return torch.empty((0, 3, img_size, img_size), dtype=torch.uint8), labels
    workers = min(16, max(1, os.cpu_count() or 4), len(paths))
    if workers == 1:
        return torch.stack([_decode_and_resize(p, img_size) for p in paths]), labels
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return torch.stack(list(pool.map(lambda p: _decode_and_resize(p, img_size), paths))), labels


def fits_in_memory(num_images: int, img_size: int) -> bool:
    """Return True when preloading `num_images` uint8 tensors fits safely within free RAM."""
    avail = 8 * 1024**3
    if os.name == "nt":
        class _Mem(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tot", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("aev", ctypes.c_ulonglong)]
        ms = _Mem(len=ctypes.sizeof(_Mem))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            avail = int(ms.avail)
    return (num_images * 3 * img_size * img_size) < avail * 0.55


def prepare_batch(
    uint8_images: torch.Tensor, mean_255: torch.Tensor, std_255: torch.Tensor,
    augment: bool = False, channels_last: bool = False,
) -> torch.Tensor:
    """Normalize a `(B, 3, H, W)` uint8 batch on-device, with optional vectorized MRI augmentation."""
    x = uint8_images.float()
    if augment:
        b, _, h, w = x.shape
        dev = x.device
        x = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.5, x.flip(-1), x)
        angles = (torch.rand(b, device=dev) * 20.0 - 10.0) * (3.14159265 / 180.0)
        cos_a, sin_a = torch.cos(angles), torch.sin(angles)
        theta = torch.zeros((b, 2, 3), device=dev, dtype=x.dtype)
        theta[:, 0, 0], theta[:, 0, 1] = cos_a, -sin_a
        theta[:, 1, 0], theta[:, 1, 1] = sin_a, cos_a
        x = F.grid_sample(x, F.affine_grid(theta, (b, 3, h, w), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
        contrast = 0.9 + 0.2 * torch.rand((b, 1, 1, 1), device=dev)
        brightness = (torch.rand((b, 1, 1, 1), device=dev) * 0.2 - 0.1) * 255.0
        x = ((x - 127.5) * contrast + 127.5 + brightness).clamp_(0.0, 255.0)
    x = x.sub_(mean_255).div_(std_255)
    return x.to(memory_format=torch.channels_last) if channels_last else x


def iter_split_batches(
    source: tuple[torch.Tensor, torch.Tensor] | pl.DataFrame,
    img_size: int, batch_size: int, device: torch.device,
    mean_255: torch.Tensor, std_255: torch.Tensor,
    shuffle: bool, augment: bool, channels_last: bool, max_batches: int | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield normalized `(images, labels)` batches from either a preloaded tensor pair or DataFrame."""
    if isinstance(source, tuple):
        images_all, labels_all = source
        order = torch.randperm(labels_all.size(0)) if shuffle else torch.arange(labels_all.size(0))
        for b_idx, start in enumerate(range(0, labels_all.size(0), batch_size)):
            if max_batches is not None and b_idx >= max_batches:
                break
            idx = order[start : start + batch_size]
            yield (
                prepare_batch(images_all[idx].to(device, non_blocking=True), mean_255, std_255, augment, channels_last),
                labels_all[idx].to(device, non_blocking=True),
            )
        return

    df = source.sample(fraction=1.0, shuffle=True) if shuffle else source
    chunk_rows = max(batch_size * 16, 1024)
    emitted = 0
    for c_start in range(0, df.height, chunk_rows):
        imgs_u8, lbls = load_split_tensors(df.slice(c_start, chunk_rows), img_size=img_size)
        for start in range(0, lbls.size(0), batch_size):
            if max_batches is not None and emitted >= max_batches:
                return
            emitted += 1
            yield (
                prepare_batch(imgs_u8[start : start + batch_size].to(device, non_blocking=True), mean_255, std_255, augment, channels_last),
                lbls[start : start + batch_size].to(device, non_blocking=True),
            )
