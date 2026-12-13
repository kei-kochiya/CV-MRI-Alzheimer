"""Thread-safe ResNet34 inference, Grad-CAM explainability, and PDF report export."""

from __future__ import annotations

import argparse
import base64
import datetime
import io
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from fpdf import FPDF
from PIL import Image

from alzheimer_mri.config import CLASS_LABELS, CLASS_NAMES
from alzheimer_mri.data import get_transforms
from alzheimer_mri.gradcam import GradCAM, render_overlay
from alzheimer_mri.model import build_resnet34, load_checkpoint, resolve_device


@dataclass(slots=True)
class PredictionResult:
    predicted_class: str
    display_label: str
    confidence: float
    probabilities: dict[str, float]
    heatmap_overlay: Image.Image
    raw_heatmap: np.ndarray
    model_mode: str


def image_to_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL image to a base64 data URL using fast PNG compression."""
    buf = io.BytesIO()
    image.save(buf, format=fmt, **({"compress_level": 1} if fmt.upper() == "PNG" else {}))
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _latin1(text: str) -> str:
    return text.encode("latin-1", "replace").decode("latin-1")


def _fit_box(image: Image.Image, max_w: float = 82.0, max_h: float = 86.0) -> tuple[float, float]:
    scale = min(max_w / max(image.width, 1), max_h / max(image.height, 1))
    return image.width * scale, image.height * scale


def create_pdf_report(original_image: Image.Image, overlay_image: Image.Image, result: PredictionResult) -> bytes:
    """Generate an in-memory clinical summary PDF containing original MRI, Grad-CAM, and scores."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "ALZHEIMER MRI SCREENING REPORT", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(3)

    pdf.set_font("Helvetica", size=10)
    ts = datetime.datetime.now(datetime.UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    pdf.cell(0, 7, _latin1(f"Generated: {ts} | Backbone: PyTorch ResNet34 ({result.model_mode})"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 9, _latin1(f"Predicted Stage: {result.display_label}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 9, f"Confidence: {result.confidence * 100:.2f}%", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Class Probability Distribution:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    for cls_name, prob in result.probabilities.items():
        pdf.cell(0, 6, _latin1(f"  - {CLASS_LABELS.get(cls_name, cls_name)}: {prob * 100:.2f}%"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    y_top = pdf.get_y()
    w1, h1 = _fit_box(original_image)
    w2, h2 = _fit_box(overlay_image)
    pdf.image(original_image.convert("RGB"), x=15 + (82.0 - w1) / 2, y=y_top, w=w1, h=h1)
    pdf.image(overlay_image.convert("RGB"), x=110 + (82.0 - w2) / 2, y=y_top, w=w2, h=h2)
    pdf.set_y(y_top + max(h1, h2) + 4)

    pdf.set_font("Helvetica", "I", 9)
    pdf.cell(95, 6, "Original Axial MRI", align="C")
    pdf.cell(95, 6, "ResNet34 Grad-CAM Attention Overlay", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(
        0, 5,
        _latin1("Disclaimer: Research and educational decision support only - not a medical diagnosis."),
    )
    return bytes(pdf.output())


class AlzheimerPredictor:
    """Thread-safe inference wrapper for ResNet34 + Grad-CAM."""

    def __init__(self, checkpoint_path: Path = Path("artifacts/resnet34_best.pt"), device_name: str = "auto", allow_untrained_fallback: bool = True):
        self.device = resolve_device(device_name)
        self.checkpoint_path = Path(checkpoint_path)
        self._lock = threading.Lock()

        if self.checkpoint_path.is_file():
            self.model, meta = load_checkpoint(self.checkpoint_path, device=self.device)
            self.class_names = tuple(meta.get("class_names", CLASS_NAMES))
            self.img_size = int(meta.get("img_size", 224))
            self.val_acc, self.epoch, self.model_mode = float(meta.get("val_acc", 0.0)), int(meta.get("epoch", 0)), "trained"
        elif allow_untrained_fallback:
            self.model = build_resnet34(len(CLASS_NAMES), pretrained=False).to(self.device).eval()
            self.class_names, self.img_size, self.val_acc, self.epoch, self.model_mode = CLASS_NAMES, 224, 0.0, 0, "preview_untrained"
        else:
            raise FileNotFoundError(f"Checkpoint not found at {self.checkpoint_path}. Run `python -m alzheimer_mri.train` first.")

        self.transform = get_transforms(img_size=self.img_size, is_train=False)
        self._cam = GradCAM(self.model)

    def predict_image(self, image: Image.Image, alpha: float = 0.42) -> PredictionResult:
        rgb = image.convert("RGB")
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        with self._lock:
            heatmap, logits = self._cam.generate(tensor)
        probs = torch.softmax(logits[0].float(), dim=0).cpu().numpy()
        idx = int(np.argmax(probs))
        cls = self.class_names[idx]
        return PredictionResult(
            predicted_class=cls, display_label=CLASS_LABELS.get(cls, cls), confidence=float(probs[idx]),
            probabilities={name: float(probs[i]) for i, name in enumerate(self.class_names)},
            heatmap_overlay=render_overlay(rgb, heatmap, alpha=alpha), raw_heatmap=heatmap, model_mode=self.model_mode,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Predict Alzheimer's stage for an MRI image.")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("artifacts/resnet34_best.pt"))
    p.add_argument("--device", type=str, default="auto")
    a = p.parse_args()
    res = AlzheimerPredictor(a.checkpoint, a.device).predict_image(Image.open(a.image))
    print(f"Mode: {res.model_mode}\nPrediction: {res.display_label} ({res.confidence * 100:.2f}%)")
    for cls, prob in res.probabilities.items():
        print(f"  {CLASS_LABELS.get(cls, cls)}: {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
