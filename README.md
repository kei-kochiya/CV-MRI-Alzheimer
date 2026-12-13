# Alzheimer's Stage Detection via MRI (PyTorch ResNet34 + Polars)

Deep learning pipeline and diagnostic web workbench for classifying axial brain MRI scans into four stages (`NonDemented`, `VeryMildDemented`, `MildDemented`, `ModerateDemented`) with ResNet34 and Grad-CAM explainability.

## Project Structure

- `src/alzheimer_mri/config.py`: Class labels and `TrainConfig` hyperparameters.
- `src/alzheimer_mri/data.py`: Polars dataset scanner, validated deterministic stratified `70 / 15 / 15` splits (`artifacts/manifest.parquet`), class weights, multithreaded image decoding, and vectorized GPU batch augmentations.
- `src/alzheimer_mri/model.py`: `torchvision.models.resnet34` builder, freeze/unfreeze helpers, AMP dtype selection, and checkpoint persistence.
- `src/alzheimer_mri/gradcam.py`: Hook-free analytical Grad-CAM fast path (`inference_mode`) for `layer4[-1]` + `autograd.grad` fallback and cached 256-entry RGB LUT rendering.
- `src/alzheimer_mri/train.py`: Two-stage training CLI (warmup + fine-tuning with `bfloat16`/AMP, `channels_last`, fused `AdamW`, cosine LR schedule, best-warmup restoration, and monotonic early stopping).
- `src/alzheimer_mri/evaluate.py`: Test-split evaluator producing `artifacts/test_predictions.parquet` and `artifacts/confusion_matrix.png`.
- `src/alzheimer_mri/predict.py`: Thread-safe inference, Grad-CAM overlay blending, and in-memory PDF report generation.
- `app.py` + `web/` + `tokens.css`: FastAPI web workbench with drag-and-drop upload, dataset sample presets, live Grad-CAM opacity slider, side-by-side comparison, and PDF export.
- `tests/test_pipeline.py` & `tests/test_invariants_and_properties.py`: Unit/API tests, Hypothesis property tests, and Z3 formal invariant proofs/counterexamples.

## Setup

```bash
uv venv .venv --system-site-packages
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip install --python .venv/Scripts/python.exe --no-deps -e .
```

## Usage

### 1. Run Tests, Property Checks & Z3 Proofs

```bash
.venv/Scripts/python.exe -m pytest -v
```

### 2. Train & Evaluate ResNet34

```bash
.venv/Scripts/python.exe -m alzheimer_mri.train --data-dir dataset --output-dir artifacts --batch-size 32 --img-size 224
.venv/Scripts/python.exe -m alzheimer_mri.evaluate --checkpoint artifacts/resnet34_best.pt
```

Optional quick smoke run on CPU:

```bash
.venv/Scripts/python.exe -m alzheimer_mri.train --dry-run --device cpu --no-pretrained --output-dir artifacts_dryrun
```

### 3. Launch the Web Workbench

```bash
.venv/Scripts/python.exe app.py --host 127.0.0.1 --port 8000 --device auto
```

Then open `http://127.0.0.1:8000` in your browser.
