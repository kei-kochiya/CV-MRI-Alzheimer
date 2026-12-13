"""Test-split evaluation with Polars prediction logs and confusion matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alzheimer_mri.config import CLASS_NAMES
from alzheimer_mri.data import (
    build_or_load_manifest,
    imagenet_stats,
    iter_split_batches,
)
from alzheimer_mri.model import amp_dtype_for, load_checkpoint, resolve_device


def plot_confusion_matrix(cm: np.ndarray, class_names: tuple[str, ...], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.colorbar(ax.imshow(cm, interpolation="nearest", cmap="Blues"), ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)),
        xticklabels=class_names, yticklabels=class_names,
        ylabel="True Label", xlabel="Predicted Label", title="ResNet34 Test Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:d}", ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.inference_mode()
def evaluate(
    checkpoint_path: Path, data_dir: Path, manifest_path: Path, output_dir: Path,
    batch_size: int = 64, num_workers: int = 4, device_name: str = "auto",
) -> dict[str, object]:
    """Evaluate a ResNet34 checkpoint on the held-out test split."""
    del num_workers
    device = resolve_device(device_name)
    is_cuda = device.type == "cuda"
    amp_dtype = amp_dtype_for(device)
    model, checkpoint = load_checkpoint(checkpoint_path, device=device)
    if is_cuda:
        model = model.to(memory_format=torch.channels_last)

    img_size = int(checkpoint.get("img_size", 224))
    class_names = tuple(checkpoint.get("class_names", CLASS_NAMES))
    test_df = build_or_load_manifest(data_dir=data_dir, manifest_path=manifest_path).filter(pl.col("split") == "test")
    if test_df.is_empty():
        return {"accuracy": 0.0, "macro_f1": 0.0, "num_samples": 0, "predictions_path": ""}

    mean_255, std_255 = imagenet_stats(device)
    prob_batches, label_batches = [], []
    for xb, yb in iter_split_batches(test_df, img_size, batch_size, device, mean_255, std_255, False, False, is_cuda):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            prob_batches.append(torch.softmax(model(xb).float(), dim=1).cpu().numpy())
        label_batches.append(yb.cpu().numpy())

    probs_matrix = np.concatenate(prob_batches, axis=0)
    all_labels = np.concatenate(label_batches, axis=0).tolist()
    all_preds = probs_matrix.argmax(axis=1).tolist()

    results_df = test_df.with_columns([
        pl.Series("pred_idx", all_preds),
        pl.Series("pred_class", [class_names[i] for i in all_preds]),
        pl.Series("confidence", probs_matrix.max(axis=1).tolist()),
        pl.Series("correct", [p == y for p, y in zip(all_preds, all_labels)]),
        *(pl.Series(f"prob_{cls}", probs_matrix[:, i].tolist()) for i, cls in enumerate(class_names)),
    ])
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "test_predictions.parquet"
    results_df.write_parquet(pred_path)

    acc = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro"))
    plot_confusion_matrix(confusion_matrix(all_labels, all_preds), class_names, output_dir / "confusion_matrix.png")

    print(f"Test Accuracy: {acc * 100:.2f}% | Macro F1: {macro_f1:.4f}")
    print(classification_report(all_labels, all_preds, target_names=list(class_names), digits=4))
    print(results_df.group_by("class_name").agg([
        pl.len().alias("samples"), pl.col("correct").mean().round(4).alias("accuracy"),
        pl.col("confidence").mean().round(4).alias("avg_confidence"),
    ]).sort("class_name"))
    return {"accuracy": acc, "macro_f1": macro_f1, "num_samples": len(all_labels), "predictions_path": str(pred_path)}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate trained ResNet34 on test split.")
    p.add_argument("--checkpoint", type=Path, default=Path("artifacts/resnet34_best.pt"))
    p.add_argument("--data-dir", type=Path, default=Path("dataset"))
    p.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.parquet"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    a = p.parse_args()
    evaluate(a.checkpoint, a.data_dir, a.manifest, a.output_dir, a.batch_size, a.num_workers, a.device)


if __name__ == "__main__":
    main()
