"""Step 3 parity tests: hand-written metrics, McNemar, stratified split, and DFT Gaussian blur."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torchvision.transforms import functional as TF

from scripts.make_splits import stratified_train_val_split
from spai_mini.config import load_config
from spai_mini.datasets import apply_dft_gaussian_blur
from spai_mini.fft_utils import gaussian_blur_dft
from spai_mini.heads import build_spai_detector
from spai_mini.metrics import (
    accuracy_score_manual,
    average_precision_score_manual,
    bootstrap_ci,
    compute_binary_metrics,
    confusion_counts_manual,
    mcnemar_test,
    precision_recall_f1_manual,
    roc_auc_score_manual,
    roc_curve_manual,
)
from spai_mini.utils import load_checkpoint


def test_metrics_parity_against_sklearn_with_ties() -> None:
    """Compare all manual ranking, ROC, AP, confusion, and PRF metrics vs sklearn (with ties)."""
    rng = np.random.default_rng(123)
    for scores_kind in ("continuous", "tie_heavy"):
        y_true = rng.integers(0, 2, size=500)
        if scores_kind == "continuous":
            y_score = rng.uniform(0.0, 1.0, size=500)
        else:
            # Many exact ties (quantized probabilities)
            y_score = np.round(rng.uniform(0.0, 1.0, size=500) * 8.0) / 8.0
        y_pred = (y_score >= 0.5).astype(np.int64)

        assert confusion_counts_manual(y_true, y_pred) == tuple(
            int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        )
        assert accuracy_score_manual(y_true, y_pred) == pytest.approx(float(accuracy_score(y_true, y_pred)), abs=1e-12)

        p_m, r_m, f_m = precision_recall_f1_manual(y_true, y_pred)
        p_s, r_s, f_s, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        assert p_m == pytest.approx(float(p_s), abs=1e-12)
        assert r_m == pytest.approx(float(r_s), abs=1e-12)
        assert f_m == pytest.approx(float(f_s), abs=1e-12)

        assert roc_auc_score_manual(y_true, y_score) == pytest.approx(float(roc_auc_score(y_true, y_score)), abs=1e-12)
        assert average_precision_score_manual(y_true, y_score) == pytest.approx(
            float(average_precision_score(y_true, y_score)), abs=1e-12
        )

        for drop_inter in (True, False):
            fpr_m, tpr_m, _ = roc_curve_manual(y_true, y_score, drop_intermediate=drop_inter)
            fpr_s, tpr_s, _ = roc_curve(y_true, y_score, drop_intermediate=drop_inter)
            assert fpr_m.shape == fpr_s.shape
            assert np.allclose(fpr_m, fpr_s, atol=1e-12)
            assert np.allclose(tpr_m, tpr_s, atol=1e-12)


def test_mcnemar_parity_against_scipy() -> None:
    """Compare exact binomial (<25 discordant) and erfc chi-squared (>=25 discordant) vs scipy.stats."""
    rng = np.random.default_rng(77)
    n = 500
    y_true = rng.integers(0, 2, size=n)

    # Test cases with b+c < 25 and b+c >= 25
    for b_cnt, c_cnt in [(0, 0), (1, 0), (8, 1), (10, 14), (15, 10), (300, 120)]:
        pred_a = y_true.copy()
        pred_b = y_true.copy()
        # First b_cnt entries: A right, B wrong; next c_cnt entries: A wrong, B right
        pred_b[:b_cnt] = 1 - y_true[:b_cnt]
        pred_a[b_cnt : b_cnt + c_cnt] = 1 - y_true[b_cnt : b_cnt + c_cnt]

        res = mcnemar_test(y_true, pred_a, pred_b)
        assert res["b"] == b_cnt
        assert res["c"] == c_cnt

        n_disc = b_cnt + c_cnt
        if n_disc == 0:
            assert res["p_value"] == 1.0
        elif n_disc < 25:
            ref_p = float(binomtest(k=min(b_cnt, c_cnt), n=n_disc, p=0.5, alternative="two-sided").pvalue)
            assert res["p_value"] == pytest.approx(ref_p, abs=1e-12)
        else:
            ref_stat = (abs(b_cnt - c_cnt) - 1.0) ** 2 / n_disc
            ref_p = float(chi2.sf(ref_stat, df=1))
            assert res["statistic"] == pytest.approx(ref_stat, abs=1e-12)
            assert res["p_value"] == pytest.approx(ref_p, rel=1e-12, abs=1e-15)


def test_stratified_split_parity() -> None:
    """Verify NumPy permutation stratified split matches sklearn class counts and is disjoint/deterministic."""
    rows = [{"path": f"real_{i}.jpg", "label": 0, "split": "train", "source": "x"} for i in range(150)]
    rows += [{"path": f"fake_{i}.jpg", "label": 1, "split": "train", "source": "x"} for i in range(50)]

    tr1, va1 = stratified_train_val_split(rows, val_fraction=0.1, seed=42)
    tr2, va2 = stratified_train_val_split(rows, val_fraction=0.1, seed=42)
    assert tr1 == tr2 and va1 == va2

    tr_ref, va_ref = train_test_split(rows, test_size=0.1, stratify=[int(r["label"]) for r in rows], random_state=42)
    assert len(tr1) == len(tr_ref) and len(va1) == len(va_ref)
    assert sum(int(r["label"]) == 0 for r in va1) == sum(int(r["label"]) == 0 for r in va_ref)
    assert sum(int(r["label"]) == 1 for r in va1) == sum(int(r["label"]) == 1 for r in va_ref)
    assert {r["path"] for r in tr1}.isdisjoint({r["path"] for r in va1})


def test_gaussian_blur_dft_parity() -> None:
    """Verify dft2 frequency-domain Gaussian blur matches spatial 2D circular Gaussian convolution."""
    torch.manual_seed(0)
    x = torch.rand(2, 3, 32, 32, dtype=torch.float32)

    for sigma in (0.5, 1.0):
        h, w = 32, 32
        dy = torch.arange(h, dtype=torch.float32)
        dy = torch.minimum(dy, float(h) - dy)
        gy = torch.exp(-0.5 * (dy / sigma) ** 2)
        gy = gy / gy.sum()

        dx = torch.arange(w, dtype=torch.float32)
        dx = torch.minimum(dx, float(w) - dx)
        gx = torch.exp(-0.5 * (dx / sigma) ** 2)
        gx = gx / gx.sum()
        kernel = torch.outer(gy, gx)

        # Direct spatial circular convolution oracle
        y_spatial = torch.zeros_like(x)
        for iy in range(h):
            for ix in range(w):
                y_spatial = y_spatial + kernel[iy, ix] * torch.roll(x, shifts=(iy, ix), dims=(-2, -1))
        y_spatial = y_spatial.clamp(0.0, 1.0)

        y_dft = gaussian_blur_dft(x, sigma=sigma)
        max_diff = float((y_dft - y_spatial).abs().max())
        assert max_diff <= 1e-5

    # Compare DFT blur vs PIL GaussianBlur (interior matches closely; border differs due to circular wrap vs edge clamp)
    arr_u8 = (x[0].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(arr_u8, mode="RGB")
    pil_blur = np.asarray(pil_img.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float32) / 255.0
    dft_blur = np.asarray(apply_dft_gaussian_blur(pil_img, sigma=1.0), dtype=np.float32) / 255.0
    interior_mean_diff = float(np.mean(np.abs(dft_blur[4:28, 4:28] - pil_blur[4:28, 4:28])))
    print(f"\n[GaussianBlur sigma=1.0] DFT vs spatial_circ<=1e-5 | DFT vs PIL interior_mean_diff={interior_mean_diff:.4f}")
    assert interior_mean_diff < 0.01


def test_checkpoint_256_real_images_metrics_parity() -> None:
    """Rule 2 check: 256 real + 256 fake test images + full predictions match sklearn/scipy identically to 4+ decimals."""
    test_csv = Path("data/csv/test.csv")
    if not test_csv.exists():
        pytest.skip("CIFAKE data/csv/test.csv not present")

    # Load 256 real images (and 256 fake images so ROC-AUC is defined cleanly!)
    reals, fakes = [], []
    with test_csv.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["label"]) == 0 and len(reals) < 256:
                reals.append(r)
            elif int(r["label"]) == 1 and len(fakes) < 256:
                fakes.append(r)
            if len(reals) == 256 and len(fakes) == 256:
                break

    rows = reals + fakes
    imgs = [TF.to_tensor(Image.open(Path(".") / r["path"]).convert("RGB")) for r in rows]
    y_true = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.stack(imgs, dim=0).to(device)

    for name, cfg_path, ckpt_path in [
        ("detector_clean", "configs/detector_clean.yaml", "weights/detector_clean_best.pt"),
        ("detector_robust", "configs/detector_robust.yaml", "weights/detector_robust_best.pt"),
    ]:
        if not Path(ckpt_path).exists():
            pytest.skip(f"Checkpoint {ckpt_path} not present")
        cfg = load_config(cfg_path)
        det = build_spai_detector(cfg, load_backbone_weights=False).to(device)
        load_checkpoint(ckpt_path, det, map_location=device, strict=True)
        det.eval()
        with torch.no_grad():
            probs = torch.sigmoid(det(x).float()).cpu().numpy()

        # Check real-only accuracy & loss parity on first 256 reals
        real_acc_man = accuracy_score_manual(y_true[:256], (probs[:256] >= 0.5).astype(np.int64))
        real_acc_ref = float(accuracy_score(y_true[:256], (probs[:256] >= 0.5).astype(np.int64)))
        assert abs(real_acc_man - real_acc_ref) <= 1e-12

        # Check full binary metrics parity on 256+256 real/fake images
        m_man = compute_binary_metrics(y_true, probs)
        auc_ref = float(roc_auc_score(y_true, probs))
        ap_ref = float(average_precision_score(y_true, probs))
        acc_ref = float(accuracy_score(y_true, (probs >= 0.5).astype(np.int64)))

        _, lo_man, hi_man = bootstrap_ci(y_true, probs, roc_auc_score_manual, n_boot=200, seed=42)
        _, lo_ref, hi_ref = bootstrap_ci(y_true, probs, roc_auc_score, n_boot=200, seed=42)

        assert abs(float(m_man["roc_auc"]) - auc_ref) <= 1e-12
        assert abs(float(m_man["ap"]) - ap_ref) <= 1e-12
        assert abs(float(m_man["acc_05"]) - acc_ref) <= 1e-12
        assert abs(lo_man - lo_ref) <= 1e-12
        assert abs(hi_man - hi_ref) <= 1e-12

        print(
            f"\n[{name} 256-real+256-fake Step 3 parity] "
            f"real256_acc_diff={abs(real_acc_man - real_acc_ref):.2e} | "
            f"auc_diff={abs(float(m_man['roc_auc']) - auc_ref):.2e} | "
            f"ap_diff={abs(float(m_man['ap']) - ap_ref):.2e} | "
            f"ci_diff={max(abs(lo_man - lo_ref), abs(hi_man - hi_ref)):.2e}"
        )
