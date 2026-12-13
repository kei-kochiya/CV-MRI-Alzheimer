"""FastAPI web workbench for PyTorch ResNet34 Alzheimer's MRI screening."""

from __future__ import annotations

import argparse
import io
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import polars as pl
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from alzheimer_mri.config import CLASS_LABELS, CLASS_NAMES, VALID_EXTENSIONS
from alzheimer_mri.gradcam import colorize_heatmap
from alzheimer_mri.model import count_parameters
from alzheimer_mri.predict import (
    AlzheimerPredictor,
    create_pdf_report,
    image_to_data_url,
)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
DATASET_DIR = BASE_DIR / "dataset"
MANIFEST_PATH = BASE_DIR / "artifacts" / "manifest.parquet"
DEFAULT_CHECKPOINT = BASE_DIR / "artifacts" / "resnet34_best.pt"

app = FastAPI(title="neuro-mri · ResNet34 Alzheimer Screening", version="0.2.0")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

_predictor: AlzheimerPredictor | None = None
_predictor_cfg: tuple[str, Path] | None = None


def get_predictor() -> AlzheimerPredictor:
    global _predictor, _predictor_cfg
    cfg = (os.environ.get("MRI_DEVICE", "cpu"), Path(os.environ.get("MRI_CHECKPOINT", str(DEFAULT_CHECKPOINT))))
    if _predictor is None or _predictor_cfg != cfg:
        _predictor = AlzheimerPredictor(cfg[1], device_name=cfg[0], allow_untrained_fallback=True)
        _predictor_cfg = cfg
    return _predictor


@lru_cache(maxsize=4)
def _cached_counts(manifest_mtime: float, has_dataset: bool) -> dict[str, int]:
    if manifest_mtime > 0 and MANIFEST_PATH.is_file():
        grouped = pl.scan_parquet(MANIFEST_PATH).group_by("class_name").len().collect()
        return dict(zip(grouped["class_name"].to_list(), grouped["len"].to_list()))
    if not has_dataset:
        return {}
    return {
        cls: sum(1 for e in os.scandir(DATASET_DIR / cls) if e.is_file() and os.path.splitext(e.name)[1].lower() in VALID_EXTENSIONS)
        for cls in CLASS_NAMES if (DATASET_DIR / cls).is_dir()
    }


def _pick_sample_file(class_name: str) -> Path:
    if class_name not in CLASS_NAMES or not (DATASET_DIR / class_name).is_dir():
        raise HTTPException(status_code=404, detail=f"Sample preset unavailable for {class_name}")
    for entry in sorted(os.scandir(DATASET_DIR / class_name), key=lambda e: e.name):
        if entry.is_file() and os.path.splitext(entry.name)[1].lower() in VALID_EXTENSIONS:
            return Path(entry.path)
    raise HTTPException(status_code=404, detail=f"No sample MRI images found in {class_name}")


def _load_scan_request(file: UploadFile | None, sample_class: str | None, alpha: float) -> tuple[Image.Image, float]:
    clamped = float(min(max(alpha, 0.0), 1.0))
    if file is not None and file.filename:
        raw = file.file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            with Image.open(io.BytesIO(raw)) as img:
                return img.convert("RGB"), clamped
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc
    if sample_class:
        with Image.open(_pick_sample_file(sample_class)) as img:
            return img.convert("RGB"), clamped
    raise HTTPException(status_code=400, detail="Provide either an uploaded MRI file or a sample preset.")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/tokens.css")
def serve_tokens() -> FileResponse:
    return FileResponse(BASE_DIR / "tokens.css", media_type="text/css")


@app.get("/favicon.ico")
def serve_favicon() -> FileResponse:
    return FileResponse(WEB_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/api/status")
def api_status() -> dict[str, object]:
    p = get_predictor()
    mtime = MANIFEST_PATH.stat().st_mtime if MANIFEST_PATH.is_file() else 0.0
    return {
        "arch": "ResNet34", "model_mode": p.model_mode, "val_acc": p.val_acc, "epoch": p.epoch,
        "img_size": p.img_size, "device": str(p.device), "total_params": count_parameters(p.model)[0],
        "dataset_counts": _cached_counts(mtime, DATASET_DIR.is_dir()),
    }


@app.get("/api/samples")
def api_samples() -> dict[str, object]:
    items = []
    for cls in CLASS_NAMES:
        try:
            items.append({"class_name": cls, "display_label": CLASS_LABELS.get(cls, cls), "filename": _pick_sample_file(cls).name})
        except HTTPException:
            continue
    return {"items": items}


@app.post("/api/predict")
def api_predict(
    file: Annotated[UploadFile | None, File()] = None,
    sample_class: Annotated[str | None, Form()] = None,
    alpha: Annotated[float, Form()] = 0.45,
) -> dict[str, object]:
    image, clamped_alpha = _load_scan_request(file, sample_class, alpha)
    t0 = time.perf_counter()
    res = get_predictor().predict_image(image, alpha=clamped_alpha)
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "predicted_class": res.predicted_class, "display_label": res.display_label, "confidence": res.confidence,
        "probabilities": {c: {"label": CLASS_LABELS.get(c, c), "prob": prob} for c, prob in res.probabilities.items()},
        "model_mode": res.model_mode, "inference_ms": ms, "image_width": image.width, "image_height": image.height,
        "original_data_url": image_to_data_url(image),
        "heatmap_only_data_url": image_to_data_url(colorize_heatmap(res.raw_heatmap, image.size)),
        "overlay_data_url": image_to_data_url(res.heatmap_overlay),
    }


@app.post("/api/report")
def api_report(
    file: Annotated[UploadFile | None, File()] = None,
    sample_class: Annotated[str | None, Form()] = None,
    alpha: Annotated[float, Form()] = 0.45,
) -> Response:
    image, clamped_alpha = _load_scan_request(file, sample_class, alpha)
    res = get_predictor().predict_image(image, alpha=clamped_alpha)
    return Response(
        content=create_pdf_report(image, res.heatmap_overlay, res),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="alzheimer_mri_report.pdf"'},
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Run the Alzheimer MRI web workbench.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default=os.environ.get("MRI_DEVICE", "cpu"))
    a = p.parse_args()
    os.environ["MRI_DEVICE"] = a.device
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
