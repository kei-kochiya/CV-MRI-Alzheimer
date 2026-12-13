"""Two-stage PyTorch ResNet34 training with GPU batch augmentation, AMP, and Polars logging."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alzheimer_mri.config import CLASS_NAMES, TrainConfig
from alzheimer_mri.data import (
    build_or_load_manifest,
    compute_class_weights,
    fits_in_memory,
    imagenet_stats,
    iter_split_batches,
    load_split_tensors,
    summarize_manifest,
)
from alzheimer_mri.model import (
    amp_dtype_for,
    build_resnet34,
    count_parameters,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    set_backbone_trainable,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    source: tuple[torch.Tensor, torch.Tensor] | pl.DataFrame,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    amp_dtype: torch.dtype | None = None,
    img_size: int = 224,
    batch_size: int = 32,
    mean_255: torch.Tensor | None = None,
    std_255: torch.Tensor | None = None,
    channels_last: bool = False,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return `(avg_loss, accuracy)`."""
    is_train = optimizer is not None
    model.train(is_train)
    if mean_255 is None or std_255 is None:
        mean_255, std_255 = imagenet_stats(device)

    total_loss, total_correct, total_samples = 0.0, 0, 0
    batches = iter_split_batches(
        source, img_size, batch_size, device, mean_255, std_255,
        shuffle=is_train, augment=is_train, channels_last=channels_last, max_batches=max_batches,
    )
    for images, labels in batches:
        if is_train and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(images)
                loss = criterion(logits, labels)
            if is_train and optimizer is not None:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_samples += bs

    return (total_loss / total_samples, total_correct / total_samples) if total_samples else (0.0, 0.0)


def plot_training_curves(history_df: pl.DataFrame, output_path: Path, warmup_epochs: int) -> None:
    """Save accuracy and loss curves from the Polars training history DataFrame."""
    if history_df.is_empty():
        return
    epochs = list(range(1, history_df.height + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (tr_c, va_c, tr_l, va_l, title) in zip(
        axes,
        (("train_acc", "val_acc", "Train Accuracy", "Val Accuracy", "Accuracy"),
         ("train_loss", "val_loss", "Train Loss", "Val Loss", "Loss")),
    ):
        ax.plot(epochs, history_df[tr_c].to_list(), label=tr_l)
        ax.plot(epochs, history_df[va_c].to_list(), label=va_l)
        if 0 < warmup_epochs < len(epochs):
            ax.axvline(x=warmup_epochs, color="#666666", linestyle="--", label="Fine-tune start")
        ax.set(title=title, xlabel="Epoch")
        ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train(config: TrainConfig) -> pl.DataFrame:
    """Execute two-stage ResNet34 training and return the Polars history DataFrame."""
    set_seed(config.seed)
    device = resolve_device(config.device)
    is_cuda = device.type == "cuda"
    amp_dtype = amp_dtype_for(device) if (config.use_amp and is_cuda) else None
    if is_cuda:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    manifest_df = build_or_load_manifest(
        config.data_dir, config.manifest_path, config.train_ratio, config.val_ratio, config.test_ratio, config.seed
    )
    print("Dataset split summary:\n", summarize_manifest(manifest_df))

    max_samples = config.max_batches * config.batch_size if config.max_batches is not None else None
    split_dfs = {s: manifest_df.filter(pl.col("split") == s) for s in ("train", "val")}
    preload = fits_in_memory(max_samples * 2 if max_samples else manifest_df.height, config.img_size)
    sources: dict[str, tuple[torch.Tensor, torch.Tensor] | pl.DataFrame] = {
        s: load_split_tensors(df, config.img_size, max_samples) if preload else df for s, df in split_dfs.items()
    }

    mean_255, std_255 = imagenet_stats(device)
    model = build_resnet34(len(CLASS_NAMES), config.pretrained, config.dropout).to(
        device=device, memory_format=torch.channels_last if is_cuda else torch.preserve_format
    )
    weights = (
        torch.tensor(compute_class_weights(manifest_df, len(CLASS_NAMES)), dtype=torch.float32, device=device)
        if config.use_class_weights else None
    )
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=config.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    history_rows: list[dict[str, object]] = []
    best_val_acc, best_val_loss, global_epoch = -1.0, float("inf"), 0

    for stage_name, num_epochs, lr, backbone_trainable in (
        ("warmup", config.warmup_epochs, config.warmup_lr, False),
        ("finetune", config.finetune_epochs, config.finetune_lr, True),
    ):
        if num_epochs <= 0:
            continue
        if stage_name == "finetune" and config.checkpoint_path.is_file():
            model.load_state_dict(load_checkpoint(config.checkpoint_path, device=device)[0].state_dict())

        set_backbone_trainable(model, trainable=backbone_trainable)
        total_p, train_p = count_parameters(model)
        print(f"\n[{stage_name.upper()}] device={device} amp={amp_dtype} params={train_p:,}/{total_p:,} lr={lr}")

        optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=config.weight_decay, fused=is_cuda)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(num_epochs, 1))
        stale_epochs = 0

        for stage_epoch in range(1, num_epochs + 1):
            global_epoch += 1
            t0 = time.perf_counter()
            epoch_lr = float(optimizer.param_groups[0]["lr"])
            kw = {
                "criterion": criterion, "device": device, "amp_dtype": amp_dtype, "img_size": config.img_size,
                "batch_size": config.batch_size, "mean_255": mean_255, "std_255": std_255,
                "channels_last": is_cuda, "max_batches": config.max_batches,
            }
            tr_loss, tr_acc = run_epoch(model, sources["train"], optimizer=optimizer, scaler=scaler, **kw)
            va_loss, va_acc = run_epoch(model, sources["val"], **kw)
            scheduler.step()
            elapsed = time.perf_counter() - t0

            history_rows.append({
                "global_epoch": global_epoch, "stage": stage_name, "stage_epoch": stage_epoch,
                "train_loss": round(tr_loss, 5), "train_acc": round(tr_acc, 5),
                "val_loss": round(va_loss, 5), "val_acc": round(va_acc, 5),
                "lr": epoch_lr, "duration_sec": round(elapsed, 2),
            })
            print(f"Epoch {global_epoch:02d} ({stage_name}) | train={tr_loss:.4f}/{tr_acc:.4f} | val={va_loss:.4f}/{va_acc:.4f} | {elapsed:.1f}s")

            if (va_acc > best_val_acc) or (va_acc == best_val_acc and va_loss < best_val_loss):
                best_val_acc, best_val_loss, stale_epochs = va_acc, va_loss, 0
                save_checkpoint(config.checkpoint_path, model, config, global_epoch, va_acc, va_loss)
            else:
                stale_epochs += 1
                if stale_epochs >= config.early_stopping_patience:
                    print(f"Early stopping triggered in {stage_name} at epoch {global_epoch}.")
                    break

    history_df = pl.DataFrame(history_rows)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    history_df.write_parquet(config.history_path)
    history_df.write_csv(config.output_dir / "training_history.csv")
    plot_training_curves(history_df, config.output_dir / "training_curves.png", config.warmup_epochs)
    print(f"\nBest validation accuracy: {best_val_acc:.4f} -> {config.checkpoint_path}")
    return history_df


def main() -> None:
    p = argparse.ArgumentParser(description="Train ResNet34 on Alzheimer's MRI dataset.")
    p.add_argument("--data-dir", type=Path, default=Path("dataset"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--finetune-epochs", type=int, default=15)
    p.add_argument("--warmup-lr", type=float, default=1e-3)
    p.add_argument("--finetune-lr", type=float, default=1e-4)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Run 1 warmup + 1 finetune epoch with 2 batches.")
    a = p.parse_args()
    train(TrainConfig(
        data_dir=a.data_dir, output_dir=a.output_dir, img_size=a.img_size, batch_size=a.batch_size,
        num_workers=0 if a.dry_run else a.num_workers, warmup_epochs=1 if a.dry_run else a.warmup_epochs,
        finetune_epochs=1 if a.dry_run else a.finetune_epochs, warmup_lr=a.warmup_lr, finetune_lr=a.finetune_lr,
        device=a.device, use_amp=not a.no_amp, pretrained=not a.no_pretrained, max_batches=2 if a.dry_run else None,
    ))


if __name__ == "__main__":
    main()
