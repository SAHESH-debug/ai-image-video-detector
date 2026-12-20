"""Dataset shortcut & bias sanity check (metadata, mean spectra, trivial classifiers)."""

from __future__ import annotations

import csv
import hashlib
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import parse_config_args, seed_everything
from spai_mini.fft_utils import fft2c
from spai_mini.metrics import accuracy_score_manual, roc_auc_score_manual

# Standard IJG luminance quantization table (quality=50 reference) for JPEG quality estimation
_IJG_LUMA_50 = np.array(
    [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ],
    dtype=np.float64,
)


def estimate_jpeg_quality(img: Image.Image) -> int | None:
    """Estimate approximate IJG JPEG quality (1..100) from luminance quantization table 0."""
    q_tables = getattr(img, "quantization", None)
    if not q_tables or 0 not in q_tables:
        return None
    q0 = np.asarray(q_tables[0], dtype=np.float64)
    if q0.shape != (64,):
        return None
    if np.all(q0 <= 1.0):
        return 100
    # Ignore DC term [0], compare ratio against IJG Q=50 table
    ratios = (q0[1:] / _IJG_LUMA_50[1:]) * 100.0
    scale = float(np.median(ratios))
    if scale <= 100.0:
        quality = int(round((200.0 - scale) / 2.0))
    else:
        quality = int(round(5000.0 / scale))
    return max(1, min(100, quality))


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _scan_one_image(args: tuple[int, dict[str, str], bool]) -> tuple:
    idx, row, need_clf_feats = args
    path = ROOT / row["path"]
    label = int(row["label"])
    size_bytes = path.stat().st_size

    with Image.open(path) as im:
        fmt = str(im.format)
        mode = str(im.mode)
        size_wh = im.size
        q_est = estimate_jpeg_quality(im)
        q_hash = None
        if q_est is not None:
            q_bytes = repr(sorted(im.quantization.items())).encode("utf-8")
            q_hash = hashlib.md5(q_bytes).hexdigest()[:8]
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    fft_rgb = fft2c(torch.from_numpy(arr).permute(2, 0, 1)).permute(1, 2, 0).numpy()
    log_mag_rgb = np.log1p(np.abs(fft_rgb))
    spec_mean = log_mag_rgb.mean(axis=2)

    fft_feat = None
    hist_feat = None
    if need_clf_feats:
        fft_feat = log_mag_rgb.reshape(-1)
        ch_hists = [
            np.histogram(arr[:, :, c], bins=32, range=(0.0, 1.0), density=True)[0]
            for c in range(3)
        ]
        hist_feat = np.concatenate(ch_hists).astype(np.float32)

    return label, fmt, mode, size_wh, size_bytes, q_est, q_hash, spec_mean, fft_feat, hist_feat


def inspect_metadata_and_features(
    rows: list[dict[str, str]],
    max_clf_samples: int | None = None,
    workers: int = 8,
) -> dict[str, object]:
    """Scan images for format/mode/size/JPEG-quality metadata, mean spectra, and trivial features."""
    formats: dict[int, Counter[str]] = {0: Counter(), 1: Counter()}
    modes: dict[int, Counter[str]] = {0: Counter(), 1: Counter()}
    sizes_wh: dict[int, Counter[tuple[int, int]]] = {0: Counter(), 1: Counter()}
    qtable_hashes: dict[int, Counter[str]] = {0: Counter(), 1: Counter()}
    jpeg_qualities: dict[int, list[int]] = {0: [], 1: []}
    file_bytes: dict[int, list[int]] = {0: [], 1: []}

    spec_sum = {0: np.zeros((32, 32), dtype=np.float64), 1: np.zeros((32, 32), dtype=np.float64)}
    spec_counts = {0: 0, 1: 0}

    fft_feats: list[np.ndarray] = []
    hist_feats: list[np.ndarray] = []
    labels: list[int] = []

    tasks = [
        (idx, row, max_clf_samples is None or idx < max_clf_samples)
        for idx, row in enumerate(rows)
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for res in tqdm(pool.map(_scan_one_image, tasks), total=len(tasks), desc="Scanning images"):
            label, fmt, mode, size_wh, size_bytes, q_est, q_hash, spec_mean, fft_feat, hist_feat = res
            formats[label][fmt] += 1
            modes[label][mode] += 1
            sizes_wh[label][size_wh] += 1
            file_bytes[label].append(size_bytes)
            if q_est is not None:
                jpeg_qualities[label].append(q_est)
                if q_hash is not None:
                    qtable_hashes[label][q_hash] += 1
            spec_sum[label] += spec_mean
            spec_counts[label] += 1
            if fft_feat is not None and hist_feat is not None:
                fft_feats.append(fft_feat)
                hist_feats.append(hist_feat)
                labels.append(label)

    mean_spec = {c: spec_sum[c] / max(1, spec_counts[c]) for c in (0, 1)}
    return {
        "formats": formats,
        "modes": modes,
        "sizes_wh": sizes_wh,
        "qtable_hashes": qtable_hashes,
        "jpeg_qualities": jpeg_qualities,
        "file_bytes": file_bytes,
        "mean_spec": mean_spec,
        "X_fft": np.stack(fft_feats, axis=0),
        "X_hist": np.stack(hist_feats, axis=0),
        "y": np.asarray(labels, dtype=np.int64),
    }


def evaluate_linear_shortcut(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> tuple[float, float]:
    """Fit a standardized LogisticRegression on trivial features and return (val_acc, val_auc)."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)
    clf = LogisticRegression(max_iter=1000, random_state=seed, C=1.0)
    clf.fit(X_tr_s, y_train)
    probs = clf.predict_proba(X_va_s)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)
    return accuracy_score_manual(y_val, preds), roc_auc_score_manual(y_val, probs)


def plot_mean_spectra(mean_real: np.ndarray, mean_fake: np.ndarray, out_path: Path) -> None:
    """Save 3-panel mean log-magnitude spectrum figure (Real, Fake, Fake - Real)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    diff = mean_fake - mean_real
    vmax_diff = float(np.max(np.abs(diff)))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    im0 = axes[0].imshow(mean_real, cmap="viridis")
    axes[0].set_title("Mean Log-FFT (Real)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(mean_fake, cmap="viridis")
    axes[1].set_title("Mean Log-FFT (Fake)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(diff, cmap="coolwarm", vmin=-vmax_diff, vmax=vmax_diff)
    axes[2].set_title("Difference (Fake - Real)")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.set_xlabel("u (freq x)")
        ax.set_ylabel("v (freq y)")

    fig.suptitle("CIFAKE Train Split: Mean 2D Centered Log-Magnitude Spectrum", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_metadata_distributions(train_stats: dict[str, object], out_path: Path) -> None:
    """Plot file size and estimated JPEG quality distributions per class."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_bytes = train_stats["file_bytes"]
    jpeg_q = train_stats["jpeg_qualities"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(file_bytes[0], bins=40, alpha=0.6, label="Real (0)", density=True)
    axes[0].hist(file_bytes[1], bins=40, alpha=0.6, label="Fake (1)", density=True)
    axes[0].set_title("File Size Distribution (bytes)")
    axes[0].set_xlabel("Bytes")
    axes[0].legend()

    if jpeg_q[0] or jpeg_q[1]:
        axes[1].hist(jpeg_q[0], bins=range(50, 102, 2), alpha=0.6, label="Real (0)", density=True)
        axes[1].hist(jpeg_q[1], bins=range(50, 102, 2), alpha=0.6, label="Fake (1)", density=True)
        axes[1].set_title("Estimated JPEG Quality")
        axes[1].set_xlabel("Quality")
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "No JPEG quantization tables found", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _format_bytes_summary(vals: list[int]) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    return (
        f"mean={arr.mean():.1f}, std={arr.std():.1f}, "
        f"min={int(arr.min())}, median={np.median(arr):.1f}, max={int(arr.max())}"
    )


def _format_q_summary(vals: list[int]) -> str:
    if not vals:
        return "none (non-JPEG)"
    cnt = Counter(vals)
    top = ", ".join(f"Q={k}:{v}" for k, v in cnt.most_common(5))
    arr = np.asarray(vals, dtype=np.float64)
    return f"mean={arr.mean():.2f}, min={int(arr.min())}, max={int(arr.max())} (top: {top})"


def main() -> None:
    cfg, _ = parse_config_args("Run CIFAKE shortcut / bias sanity check")
    seed_everything(cfg.project.seed)

    csv_dir = Path(cfg.data.csv_dir)
    train_rows = load_rows(csv_dir / "train.csv")
    val_rows = load_rows(csv_dir / "val.csv")

    # Shuffle deterministically before taking subsample for logistic regression fit
    rng = np.random.default_rng(cfg.project.seed)
    perm = rng.permutation(len(train_rows))
    train_rows_shuffled = [train_rows[i] for i in perm]

    print("Inspecting train split (90,000 images; fitting trivial classifiers on 20,000 subset)...")
    train_stats = inspect_metadata_and_features(train_rows_shuffled, max_clf_samples=20000)

    print("Inspecting val split (10,000 images)...")
    val_stats = inspect_metadata_and_features(val_rows, max_clf_samples=None)

    fft_acc, fft_auc = evaluate_linear_shortcut(
        train_stats["X_fft"], train_stats["y"], val_stats["X_fft"], val_stats["y"], seed=cfg.project.seed
    )
    hist_acc, hist_auc = evaluate_linear_shortcut(
        train_stats["X_hist"], train_stats["y"], val_stats["X_hist"], val_stats["y"], seed=cfg.project.seed
    )

    results_dir = Path(cfg.project.results_dir)
    fig_dir = results_dir / "figures"
    spectra_fig = fig_dir / "mean_spectra_real_vs_fake.png"
    meta_fig = fig_dir / "shortcut_check_distributions.png"

    plot_mean_spectra(train_stats["mean_spec"][0], train_stats["mean_spec"][1], spectra_fig)
    plot_metadata_distributions(train_stats, meta_fig)

    shortcut_flag = fft_acc >= 0.98 or hist_acc >= 0.98
    verdict = (
        "HIGH SHORTCUT RISK: at least one trivial linear baseline exceeds 98% validation accuracy."
        if shortcut_flag
        else "MODERATE / NO TRIVIAL LINEAR SHORTCUT (>98%): trivial linear baselines are below 98%, though spectral/format differences should still be monitored."
    )

    report_path = results_dir / "shortcut_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_md = f"""# CIFAKE Shortcut & Bias Sanity Check

Evaluated on `train.csv` (90,000 images) and `val.csv` (10,000 images). `test.csv` was **not** touched.

## 1. File Metadata per Class (Train Split)

| Metric | Real (`label=0`) | Fake (`label=1`) |
| --- | --- | --- |
| Formats | `{dict(train_stats['formats'][0])}` | `{dict(train_stats['formats'][1])}` |
| Image modes | `{dict(train_stats['modes'][0])}` | `{dict(train_stats['modes'][1])}` |
| Dimensions `(W, H)` | `{dict(train_stats['sizes_wh'][0])}` | `{dict(train_stats['sizes_wh'][1])}` |
| File size (bytes) | {_format_bytes_summary(train_stats['file_bytes'][0])} | {_format_bytes_summary(train_stats['file_bytes'][1])} |
| Est. JPEG quality | {_format_q_summary(train_stats['jpeg_qualities'][0])} | {_format_q_summary(train_stats['jpeg_qualities'][1])} |
| JPEG q-table hashes | `{dict(train_stats['qtable_hashes'][0])}` | `{dict(train_stats['qtable_hashes'][1])}` |

## 2. Trivial Baseline Classifiers (Fit on 20k Train, Eval on 10k Val)

| Model | Val Accuracy | Val ROC-AUC |
| --- | --- | --- |
| Logistic Regression on flattened log-FFT magnitudes (3,072 dims) | **{fft_acc:.4f}** | **{fft_auc:.4f}** |
| Logistic Regression on RGB pixel histograms (96 dims) | **{hist_acc:.4f}** | **{hist_auc:.4f}** |

## 3. Verdict & Interpretation

{verdict}

- Mean log-magnitude spectra saved to `{spectra_fig.as_posix()}`.
- File-size & JPEG quality distributions saved to `{meta_fig.as_posix()}`.
- Even if clean accuracies are high, corruption robustness (`test_jpeg*`, `test_blur*`, `test_resize24`, `test_noise002`) and cross-generator generalization (`SD-Turbo`) remain essential to verify genuine spectral representations rather than dataset quirks.
"""
    report_path.write_text(report_md, encoding="utf-8")
    print(report_md)


if __name__ == "__main__":
    main()
