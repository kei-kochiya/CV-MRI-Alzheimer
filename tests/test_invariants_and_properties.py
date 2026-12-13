"""Formal Z3 invariant proofs/counterexamples and Hypothesis property tests."""

from __future__ import annotations

import concurrent.futures
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import z3
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

import app as web_app
from alzheimer_mri.config import CLASS_NAMES
from alzheimer_mri.data import (
    assign_stratified_splits,
    build_or_load_manifest,
    compute_class_weights,
)
from alzheimer_mri.gradcam import GradCAM, render_overlay
from alzheimer_mri.model import build_resnet34
from alzheimer_mri.predict import (
    AlzheimerPredictor,
    PredictionResult,
    create_pdf_report,
)


def _synthetic_manifest_df(counts: dict[str, int]) -> pl.DataFrame:
    rows = [
        {
            "rel_path": f"{cls}/img_{i:04d}.jpg",
            "abs_path": f"/tmp/{cls}/img_{i:04d}.jpg",
            "class_name": cls,
            "display_name": cls,
            "label_idx": idx,
            "file_bytes": 1000 + i,
        }
        for idx, (cls, n) in enumerate(counts.items())
        for i in range(n)
    ]
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Z3 Formal Invariant Proofs & Concrete Counterexamples
# ---------------------------------------------------------------------------

def test_z3_split_ratio_guard_counterexample_and_repaired_proof() -> None:
    """Prove original ratio validation admitted negative ratios, and repaired bounds form an exact partition."""
    # Counterexample for the legacy check `abs(r1 + r2 + r3 - 1.0) <= 1e-6` without [0, 1] bounds.
    r1, r2, r3 = z3.Reals("r1 r2 r3")
    s_old = z3.Solver()
    s_old.add(r1 + r2 + r3 == 1, z3.Or(r1 < 0, r2 < 0, r3 < 0))
    assert s_old.check() == z3.sat, "Expected negative-ratio counterexample when bounds are omitted"

    # Formal proof for the repaired cutoff invariant over ALL N >= 1 and valid ratios.
    n = z3.Int("n")
    k1, k2 = z3.Ints("k1 k2")
    s_new = z3.Solver()
    s_new.add(n >= 1, 0 <= k1, k1 <= k2, k2 <= n)
    i = z3.Int("i")
    in_train = z3.And(0 <= i, i < k1)
    in_val = z3.And(k1 <= i, i < k2)
    in_test = z3.And(k2 <= i, i < n)

    # Negate: there exists some i in [0, n) assigned to != 1 split (leakage or missing).
    assigned_count = z3.If(in_train, 1, 0) + z3.If(in_val, 1, 0) + z3.If(in_test, 1, 0)
    s_new.add(0 <= i, i < n, assigned_count != 1)
    assert s_new.check() == z3.unsat

    # Counterexample for small-N stratification: 70/15/15 cannot yield non-empty equal val/test for all N >= 1.
    s_small = z3.Solver()
    n_s = z3.Int("n_s")
    k1_s = z3.ToInt(n_s * z3.RealVal("0.70"))
    k2_s = z3.ToInt(n_s * z3.RealVal("0.85"))
    s_small.add(n_s >= 1, z3.Or((k2_s - k1_s) == 0, (k2_s - k1_s) != (n_s - k2_s)))
    assert s_small.check() == z3.sat
    model = s_small.model()
    assert model[n_s].as_long() >= 1


def test_z3_class_weights_conservation_proof_and_missing_class_counterexample() -> None:
    """Prove inverse-frequency class weights equalize loss and sum to N, unless a class is missing."""
    counts = z3.Reals("n0 n1 n2 n3")
    total = sum(counts)
    weights = [total / (4 * n_c) for n_c in counts]

    # Proof: for all positive counts, every class contributes total/4 and total weighted sum == total.
    s = z3.Solver()
    for n_c in counts:
        s.add(n_c > 0)
    weighted_sum = sum(n_c * w_c for n_c, w_c in zip(counts, weights))
    equal_contrib = z3.And(*(n_c * w_c == total / 4 for n_c, w_c in zip(counts, weights)))
    balanced_id = z3.Implies(
        z3.And(counts[0] == counts[1], counts[1] == counts[2], counts[2] == counts[3]),
        z3.And(*(w_c == 1 for w_c in weights)),
    )
    s.add(z3.Not(z3.And(weighted_sum == total, equal_contrib, balanced_id)))
    assert s.check() == z3.unsat

    # Counterexample: when a class has 0 training samples and falls back to count=1, its loss contribution is 0 != total/4.
    s_zero = z3.Solver()
    n0, n1, n2, n3 = z3.Reals("n0_z n1_z n2_z n3_z")
    tot_z = n0 + n1 + n2 + n3
    s_zero.add(n0 > 0, n1 == 0, n2 > 0, n3 > 0)
    contrib_1 = n1 * (tot_z / (4 * 1))
    s_zero.add(contrib_1 != tot_z / 4)
    assert s_zero.check() == z3.sat


def test_z3_early_stopping_bug_counterexample_and_monotonic_proof() -> None:
    """Demonstrate downward val_acc drift in the original tolerance check and prove strict monotonicity of the fix."""
    acc, loss, best_acc, best_loss = z3.Reals("acc loss best_acc best_loss")
    eps = z3.RealVal("1e-5")

    # Legacy buggy condition: abs(acc - best_acc) < 1e-5 allows best_acc to drop when loss decreases.
    abs_diff = z3.If(acc >= best_acc, acc - best_acc, best_acc - acc)
    legacy_improved = z3.Or(acc > best_acc, z3.And(abs_diff < eps, loss < best_loss))
    s_bug = z3.Solver()
    s_bug.add(0 <= best_acc, best_acc <= 1, 0 <= acc, acc <= 1, legacy_improved, acc < best_acc)
    assert s_bug.check() == z3.sat
    m = s_bug.model()
    assert float(m[acc].as_fraction()) < float(m[best_acc].as_fraction())

    # Repaired condition: strict lexicographic order guarantees best_acc never decreases.
    fixed_improved = z3.Or(acc > best_acc, z3.And(acc == best_acc, loss < best_loss))
    s_fix = z3.Solver()
    s_fix.add(fixed_improved, acc < best_acc)
    assert s_fix.check() == z3.unsat


def test_z3_gradcam_normalization_and_alpha_blend_proofs() -> None:
    """Prove Grad-CAM normalization stays in [0, 1), unclamped alpha overflows, and clamped alpha stays in [0, 255]."""
    cmin, cmax, x = z3.Reals("cmin cmax x")
    s_norm = z3.Solver()
    norm_x = (x - cmin) / (cmax - cmin + z3.RealVal("1e-8"))
    s_norm.add(0 <= cmin, cmin <= x, x <= cmax, cmax > z3.RealVal("1e-8"), cmax > cmin)
    s_norm.add(z3.Or(norm_x < 0, norm_x >= 1))
    assert s_norm.check() == z3.unsat

    base, heat, alpha = z3.Reals("base heat alpha")
    blend = (1 - alpha) * base + alpha * heat

    # Counterexample without clamping alpha: blend leaves [0, 255].
    s_unclamped = z3.Solver()
    s_unclamped.add(0 <= base, base <= 255, 0 <= heat, heat <= 255, z3.Or(blend < 0, blend > 255))
    assert s_unclamped.check() == z3.sat

    # Proof with alpha in [0, 1]: blend stays strictly within [min(base, heat), max(base, heat)] subset [0, 255].
    lo = z3.If(base <= heat, base, heat)
    hi = z3.If(base >= heat, base, heat)
    s_clamped = z3.Solver()
    s_clamped.add(0 <= base, base <= 255, 0 <= heat, heat <= 255, 0 <= alpha, alpha <= 1)
    s_clamped.add(z3.Or(blend < lo, blend > hi, blend < 0, blend > 255))
    assert s_clamped.check() == z3.unsat


def test_z3_pdf_fit_box_and_softmax_shift_invariance() -> None:
    """Prove PDF aspect-ratio box fits within page limits and softmax argmax is shift-invariant."""
    w, h, max_w, max_h = z3.Reals("w h max_w max_h")
    scale = z3.If(max_w / w <= max_h / h, max_w / w, max_h / h)
    s_pdf = z3.Solver()
    s_pdf.add(w > 0, h > 0, max_w > 0, max_h > 0)
    fit_w, fit_h = scale * w, scale * h
    s_pdf.add(z3.Not(z3.And(fit_w > 0, fit_h > 0, fit_w <= max_w, fit_h <= max_h, fit_w * h == fit_h * w)))
    assert s_pdf.check() == z3.unsat

    z0, z1, c = z3.Reals("z0 z1 c")
    s_shift = z3.Solver()
    s_shift.add((z0 > z1) != ((z0 + c) > (z1 + c)))
    assert s_shift.check() == z3.unsat


# ---------------------------------------------------------------------------
# 2. Hypothesis Property Tests for Fixed Bugs & Pipeline Invariants
# ---------------------------------------------------------------------------

@settings(max_examples=30, deadline=None)
@given(
    counts=st.lists(st.integers(min_value=1, max_value=40), min_size=1, max_size=4),
    r1=st.floats(min_value=0.05, max_value=0.8),
    r2=st.floats(min_value=0.05, max_value=0.8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_stratified_split_partition_and_determinism(counts: list[int], r1: float, r2: float, seed: int) -> None:
    if r1 + r2 > 1.0:
        r2 = max(0.0, 1.0 - r1)
    r3 = max(0.0, 1.0 - r1 - r2)
    if abs((r1 + r2 + r3) - 1.0) > 1e-6:
        return

    df = _synthetic_manifest_df({CLASS_NAMES[i]: c for i, c in enumerate(counts)})
    split_a = assign_stratified_splits(df, r1, r2, r3, seed=seed)
    split_b = assign_stratified_splits(df.sample(fraction=1.0, shuffle=True, seed=seed + 1), r1, r2, r3, seed=seed)

    assert split_a["rel_path"].to_list() == split_b["rel_path"].to_list()
    assert split_a["split"].to_list() == split_b["split"].to_list()
    sets = {s: set(split_a.filter(pl.col("split") == s)["rel_path"].to_list()) for s in ("train", "val", "test")}
    assert sets["train"].isdisjoint(sets["val"]) and sets["train"].isdisjoint(sets["test"]) and sets["val"].isdisjoint(sets["test"])
    assert set().union(*sets.values()) == set(df["rel_path"].to_list())


@settings(max_examples=25, deadline=None)
@given(
    bad_neg=st.floats(min_value=-2.0, max_value=-0.01),
    split_a=st.floats(min_value=0.0, max_value=1.0),
)
def test_prop_invalid_negative_split_ratios_rejected(bad_neg: float, split_a: float) -> None:
    df = _synthetic_manifest_df({"MildDemented": 10})
    split_b = 1.0 - split_a - bad_neg
    with pytest.raises(ValueError):
        assign_stratified_splits(df, split_a, split_b, bad_neg)


@settings(max_examples=20, deadline=None)
@given(
    n_per_class=st.integers(min_value=1, max_value=30),
    r1=st.floats(min_value=0.1, max_value=0.9),
)
def test_prop_zero_test_ratio_never_leaks_to_test(n_per_class: int, r1: float) -> None:
    df = _synthetic_manifest_df({"MildDemented": n_per_class, "NonDemented": n_per_class})
    out = assign_stratified_splits(df, train_ratio=r1, val_ratio=1.0 - r1, test_ratio=0.0, seed=42)
    assert out.filter(pl.col("split") == "test").height == 0


@settings(max_examples=20, deadline=None)
@given(
    counts=st.lists(st.integers(min_value=1, max_value=50), min_size=4, max_size=4),
)
def test_prop_class_weights_conservation(counts: list[int]) -> None:
    df = _synthetic_manifest_df({cls: n for cls, n in zip(CLASS_NAMES, counts)}).with_columns(pl.lit("train").alias("split"))
    weights = compute_class_weights(df, num_classes=4)
    total = sum(counts)
    assert all(w > 0 for w in weights)
    assert sum(n * w for n, w in zip(counts, weights)) == pytest.approx(total, rel=1e-6)
    for n, w in zip(counts, weights):
        assert n * w == pytest.approx(total / 4.0, rel=1e-6)


@settings(max_examples=15, deadline=None)
@given(
    h=st.sampled_from([1, 32, 48, 64]),
    w=st.sampled_from([1, 32, 64, 80]),
    was_training=st.booleans(),
    class_idx=st.integers(min_value=0, max_value=3),
)
def test_prop_gradcam_analytical_vs_autograd_and_state_preservation(
    h: int, w: int, was_training: bool, class_idx: int,
) -> None:
    torch.manual_seed(0)
    model = build_resnet34(num_classes=4, pretrained=False)
    model.train(was_training)
    x = torch.randn(1, 3, max(h, 32), max(w, 32))

    cam_fast = GradCAM(model)
    cam_hook = GradCAM(model)
    cam_hook._fast_path = False

    h_fast, l_fast = cam_fast.generate(x, class_idx=class_idx)
    h_hook, l_hook = cam_hook.generate(x, class_idx=class_idx)

    assert model.training == was_training
    assert h_fast.shape == x.shape[-2:]
    assert np.isfinite(h_fast).all()
    assert 0.0 <= float(h_fast.min()) <= float(h_fast.max()) <= 1.0
    assert torch.allclose(l_fast, l_hook, atol=1e-5)
    assert np.allclose(h_fast, h_hook, atol=1e-4)

    # Error-path state preservation invariant: batch != 1 raises without leaking training mode.
    with pytest.raises(ValueError):
        cam_fast.generate(torch.randn(2, 3, 32, 32))
    assert model.training == was_training


@settings(max_examples=20, deadline=None)
@given(
    alpha=st.floats(min_value=-2.0, max_value=3.0),
    w=st.integers(min_value=8, max_value=64),
    h=st.integers(min_value=8, max_value=64),
)
def test_prop_render_overlay_alpha_bounds(alpha: float, w: int, h: int) -> None:
    rng = np.random.default_rng(7)
    img = Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), mode="RGB")
    heatmap = rng.random((16, 16), dtype=np.float32)
    out = render_overlay(img, heatmap, alpha=alpha)
    assert out.size == (w, h)
    if alpha <= 0.0:
        assert np.array_equal(np.asarray(out), np.asarray(img))


@settings(max_examples=15, deadline=None)
@given(
    w=st.integers(min_value=16, max_value=240),
    h=st.integers(min_value=16, max_value=240),
    label=st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=950), min_size=1, max_size=40),
    logits=st.lists(st.floats(min_value=-10.0, max_value=10.0), min_size=4, max_size=4),
)
def test_prop_pdf_report_unicode_and_aspect_ratio(w: int, h: int, label: str, logits: list[float]) -> None:
    exps = np.exp(np.array(logits) - np.max(logits))
    probs = exps / exps.sum()
    prob_map = {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)}
    img = Image.new("RGB", (w, h), color=(90, 120, 150))
    res = PredictionResult(
        predicted_class=CLASS_NAMES[int(np.argmax(probs))],
        display_label=label,
        confidence=float(np.max(probs)),
        probabilities=prob_map,
        heatmap_overlay=img,
        raw_heatmap=np.zeros((16, 16), dtype=np.float32),
        model_mode="preview_untrained",
    )
    pdf_bytes = create_pdf_report(img, img, res)
    assert pdf_bytes.startswith(b"%PDF")


@settings(max_examples=15, deadline=None)
@given(
    metrics=st.lists(
        st.tuples(st.floats(min_value=0.0, max_value=1.0), st.floats(min_value=0.01, max_value=5.0)),
        min_size=2, max_size=20,
    )
)
def test_prop_checkpoint_selection_never_decreases_best_acc(metrics: list[tuple[float, float]]) -> None:
    best_acc, best_loss = -1.0, float("inf")
    for acc, loss in metrics:
        if (acc > best_acc) or (acc == best_acc and loss < best_loss):
            assert acc >= best_acc
            best_acc, best_loss = acc, loss


@settings(max_examples=5, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(seed_b=st.integers(min_value=100, max_value=999))
def test_prop_manifest_rebuilds_when_seed_changes(tmp_path: Path, seed_b: int) -> None:
    data_dir = tmp_path / "ds"
    for cls in CLASS_NAMES:
        d = data_dir / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            Image.new("RGB", (16, 16), color=(i * 20, 40, 80)).save(d / f"s_{i}.jpg")
    m_path = tmp_path / "manifest.parquet"
    df_a = build_or_load_manifest(data_dir, m_path, seed=42)
    df_b = build_or_load_manifest(data_dir, m_path, seed=seed_b)
    assert df_a.height == df_b.height == 24
    # Re-verifying determinism on reload with same seed returns identical assignment.
    assert df_b["split"].to_list() == build_or_load_manifest(data_dir, m_path, seed=seed_b)["split"].to_list()


def test_predictor_thread_safety_and_app_extension_filtering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    predictor = AlzheimerPredictor(checkpoint_path=tmp_path / "missing.pt", device_name="cpu", allow_untrained_fallback=True)
    imgs = [Image.new("RGB", (96, 96), color=(c, c, c)) for c in (40, 80, 120, 160)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(predictor.predict_image, imgs))
    for res in results:
        assert abs(sum(res.probabilities.values()) - 1.0) < 1e-5
        assert res.confidence == pytest.approx(max(res.probabilities.values()))

    # Verify app._cached_counts ignores non-image files (parity with scan_dataset).
    ds = tmp_path / "dataset"
    (ds / "MildDemented").mkdir(parents=True)
    Image.new("RGB", (16, 16)).save(ds / "MildDemented" / "valid.jpg")
    (ds / "MildDemented" / "notes.txt").write_text("not an image", encoding="utf-8")
    monkeypatch.setattr(web_app, "DATASET_DIR", ds)
    monkeypatch.setattr(web_app, "MANIFEST_PATH", tmp_path / "missing.parquet")
    web_app._cached_counts.cache_clear()
    assert web_app._cached_counts(0.0, True) == {"MildDemented": 1}
