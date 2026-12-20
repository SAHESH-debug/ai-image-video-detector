"""Stage 7: Full cross-corruption & cross-generator evaluation, bootstrap CIs, McNemar, and plots."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import functional as TF
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.baselines import build_baseline
from spai_mini.provenance import fingerprint, input_key, validated_cache
from spai_mini.config import Config, load_config, seed_everything
from spai_mini.fft_utils import gaussian_blur_dft
from spai_mini.heads import build_spai_detector
from spai_mini.inference import aggregate_logits_batch, uncertainty_band
from spai_mini.metrics import (
    accuracy_score_manual,
    bootstrap_ci,
    compute_binary_metrics,
    find_val_thresholds,
    mcnemar_test,
    roc_auc_score_manual,
    roc_curve_manual,
    upsert_metrics_row,
)
from spai_mini.preprocess import (
    apply_dft_gaussian_blur,
    apply_h264_single_frame,
    apply_pil_jpeg,
    native_crops,
    resize_whole,
)
from spai_mini.utils import load_checkpoint, resolve_device, setup_amp

MODEL_SPECS: list[tuple[str, Path, list[str], str]] = [
    ("baseline_cnn", Path("configs/baselines/cnn.yaml"), [], "baseline"),
    ("baseline_vit_sup", Path("configs/baselines/vit_sup.yaml"), [], "baseline"),
    ("detector_clean", Path("configs/detector_clean.yaml"), [], "detector"),
    ("detector_robust", Path("configs/detector_robust.yaml"), [], "detector"),
    (
        "ablation_random_backbone",
        Path("configs/detector_clean.yaml"),
        ["project.experiment_name=ablation_random_backbone", "train.random_backbone=true"],
        "detector",
    ),
    (
        "ablation_sim_only",
        Path("configs/detector_clean.yaml"),
        ["project.experiment_name=ablation_sim_only", "model.use_similarity=true", "model.use_context=false"],
        "detector",
    ),
    (
        "ablation_ctx_only",
        Path("configs/detector_clean.yaml"),
        ["project.experiment_name=ablation_ctx_only", "model.use_similarity=false", "model.use_context=true"],
        "detector",
    ),
]

TEST_SETS: list[tuple[str, str]] = [
    ("clean", "test.csv"),
    ("jpeg90", "test_jpeg90.csv"),
    ("jpeg75", "test_jpeg75.csv"),
    ("jpeg50", "test_jpeg50.csv"),
    ("blur05", "test_blur05.csv"),
    ("blur10", "test_blur10.csv"),
    ("resize24", "test_resize24.csv"),
    ("noise002", "test_noise002.csv"),
    ("sdturbo", "test_sdturbo.csv"),
]


def _read_eval_image(args: tuple[dict[str, str], int]) -> tuple[torch.Tensor, int]:
    row, image_size = args
    with Image.open(ROOT / row["path"]) as im:
        rgb = im.convert("RGB")
        if rgb.size != (image_size, image_size):
            rgb = rgb.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
        return TF.pil_to_tensor(rgb), int(row["label"])


def load_eval_tensor_loader(
    csv_path: Path,
    image_size: int,
    batch_size: int,
    workers: int = 8,
) -> DataLoader:
    """Load an evaluation CSV once into a uint8 RAM tensor and wrap in a fast TensorDataset loader."""
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    tasks = [(r, image_size) for r in rows]
    imgs: list[torch.Tensor] = []
    labels: list[int] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for t, y in tqdm(pool.map(_read_eval_image, tasks), total=len(tasks), desc=f"Loading {csv_path.stem}"):
            imgs.append(t)
            labels.append(y)
    ds = TensorDataset(torch.stack(imgs, dim=0), torch.tensor(labels, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


@torch.no_grad()
def predict_probs(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    amp_ctx_factory,
) -> tuple[np.ndarray, np.ndarray]:
    """Run model inference on a DataLoader and return (y_true, y_prob)."""
    model.eval()
    ys: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    for x, y in loader:
        if x.dtype == torch.uint8:
            x = x.to(device, non_blocking=True).float() / 255.0
        else:
            x = x.to(device, non_blocking=True)
        with amp_ctx_factory():
            logits = model(x)
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def load_trained_model(
    cfg: Config,
    kind: str,
    ckpt_path: Path,
    device: torch.device,
) -> torch.nn.Module:
    """Instantiate baseline or SPAIDetector and load trained weights."""
    if kind == "baseline":
        model = build_baseline(cfg).to(device)
        load_checkpoint(ckpt_path, model, map_location=device, strict=True)
        return model
    if kind == "detector":
        # Full checkpoint already contains backbone + head weights
        model = build_spai_detector(cfg, load_backbone_weights=False).to(device)
        load_checkpoint(ckpt_path, model, map_location=device, strict=True)
        return model
    raise ValueError(f"Unknown model kind: {kind}")


def run_mcnemar_comparisons(
    pred_dir: Path,
    results_dir: Path,
    ref_model: str = "detector_clean",
) -> pd.DataFrame:
    """Run pairwise McNemar's test on the clean test set: ref_model vs each other model."""
    ref_npz = pred_dir / f"{ref_model}_clean.npz"
    if not ref_npz.exists():
        return pd.DataFrame()
    ref_data = np.load(ref_npz)
    y_true = ref_data["y_true"]
    ref_prob = ref_data["y_prob"]
    ref_pred_05 = (ref_prob >= 0.5).astype(np.int64)

    rows: list[dict[str, object]] = []
    for npz_path in sorted(pred_dir.glob("*_clean.npz")):
        other = npz_path.stem.removesuffix("_clean")
        if other == ref_model:
            continue
        d = np.load(npz_path)
        if ("ids" in ref_data) != ("ids" in d) or ("ids" in d and not np.array_equal(d["ids"],ref_data["ids"])):
            continue
        if len(d["y_true"]) != len(y_true) or not np.array_equal(d["y_true"], y_true):
            continue
        other_pred_05 = (d["y_prob"] >= 0.5).astype(np.int64)
        mc = mcnemar_test(y_true, ref_pred_05, other_pred_05)
        rows.append(
            {
                "ref_model": ref_model,
                "other_model": other,
                "ref_acc": accuracy_score_manual(y_true, ref_pred_05),
                "other_acc": accuracy_score_manual(y_true, other_pred_05),
                "b_ref_only_correct": int(mc["b"]),
                "c_other_only_correct": int(mc["c"]),
                "chi2_stat": mc["statistic"],
                "p_value": mc["p_value"],
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(results_dir / "mcnemar_clean.csv", index=False)
    return df


def plot_roc_hypothesis_test(
    pred_dir: Path,
    test_set: str,
    model_names: list[str],
    out_path: Path,
    title: str,
) -> None:
    """Plot ROC curves framed as H0=real (x=Type I error FPR alpha, y=Power TPR)."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    plotted = 0
    for name in model_names:
        npz = pred_dir / f"{name}_{test_set}.npz"
        if not npz.exists():
            continue
        d = np.load(npz)
        fpr, tpr, _ = roc_curve_manual(d["y_true"], d["y_prob"])
        auc = roc_auc_score_manual(d["y_true"], d["y_prob"])
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.4f})")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Chance (AUC=0.50)")
    ax.axvline(0.05, color="crimson", linestyle=":", linewidth=1.5, label="Type I Error α = 5%")
    ax.set_xlabel("False Positive Rate (Type I Error α under H0: image is real)")
    ax.set_ylabel("True Positive Rate (Statistical Power = 1 - β)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_corruption_bars(metrics_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot grouped bar charts of ROC-AUC and Acc@0.5 across clean + all corruptions."""
    models = ["baseline_cnn", "baseline_vit_sup", "detector_clean", "detector_robust", "ablation_sim_only"]
    sets = [s for s, _ in TEST_SETS if (metrics_df["test_set"] == s).any()]
    present_models = [m for m in models if (metrics_df["model"] == m).any()]
    if not sets or not present_models:
        return

    for metric_col, ylabel, fname in [
        ("roc_auc", "ROC-AUC", "corruption_robustness_auc.png"),
        ("acc_05", "Accuracy @ 0.5", "corruption_robustness_acc.png"),
    ]:
        fig, ax = plt.subplots(figsize=(13, 5))
        x = np.arange(len(sets))
        width = 0.8 / len(present_models)
        for i, m in enumerate(present_models):
            vals = []
            for s in sets:
                sub = metrics_df[(metrics_df["model"] == m) & (metrics_df["test_set"] == s)]
                vals.append(float(sub.iloc[0][metric_col]) if not sub.empty else 0.0)
            ax.bar(x + (i - (len(present_models) - 1) / 2) * width, vals, width=width, label=m)

        ax.set_xticks(x)
        ax.set_xticklabels(sets, rotation=20, ha="right")
        ax.set_ylim(0.4, 1.02)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Generalization Across Corruptions & Cross-Generator ({ylabel})")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, ncol=2)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=200)
        plt.close(fig)


def write_markdown_summary(
    metrics_df: pd.DataFrame,
    mcnemar_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write a complete Markdown summary of generalization and statistical tests."""
    lines = ["# Stage 7: Full Generalization & Statistical Evaluation", ""]

    for test_set, _ in TEST_SETS:
        sub = metrics_df[metrics_df["test_set"] == test_set]
        if sub.empty:
            continue
        lines.extend(
            [
                f"## Test Set: `{test_set}` (n = {int(sub.iloc[0]['n_samples'])})",
                "",
                "| Model | ROC-AUC (95% CI) | AP | Acc@0.5 (95% CI) | Acc@val | F1@val | TPR@FPR=5% |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['model']}` | **{r['roc_auc']:.4f}** `[{r['auc_ci_low']:.4f}, {r['auc_ci_high']:.4f}]` | "
                f"{r['ap']:.4f} | {r['acc_05']:.4f} `[{r['acc_05_ci_low']:.4f}, {r['acc_05_ci_high']:.4f}]` | "
                f"{r['acc_tuned']:.4f} | {r['f1_tuned']:.4f} | {r['tpr_at_fpr5']:.4f} |"
            )
        lines.append("")

    if not mcnemar_df.empty:
        lines.extend(
            [
                "## McNemar's Test on Clean Test Set (`detector_clean` vs Baselines/Ablations)",
                "",
                "| Reference | Comparison Model | Ref Acc | Other Acc | b (Ref only) | c (Other only) | Statistic | p-value |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for _, r in mcnemar_df.iterrows():
            lines.append(
                f"| `{r['ref_model']}` | `{r['other_model']}` | {r['ref_acc']:.4f} | {r['other_acc']:.4f} | "
                f"{int(r['b_ref_only_correct'])} | {int(r['c_other_only_correct'])} | "
                f"{r['chi2_stat']:.2f} | `{r['p_value']:.3e}` |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


V2_EVAL_MODEL_SPECS: list[tuple[str, Path, list[str], str, str]] = [
    ("detector_clean", Path("configs/detector_clean.yaml"), [], "detector", "legacy32"),
    ("detector_robust", Path("configs/detector_robust.yaml"), [], "detector", "legacy32"),
    ("baseline_cnn", Path("configs/baselines/cnn.yaml"), [], "baseline", "legacy32"),
    (
        "v2_detector_ft",
        Path("configs/v2_detector.yaml"),
        [
            "project.experiment_name=v2_detector_ft",
            "train.partial_finetune=true",
            "train.finetune_blocks=2",
        ],
        "detector",
        "v2_64",
    ),
    ("v2_detector", Path("configs/v2_detector.yaml"), [], "detector", "v2_64"),
    (
        "v2_detector_no_bandlimit",
        Path("configs/v2_detector.yaml"),
        ["project.experiment_name=v2_detector_no_bandlimit", "aug.bandlimit_p=0.0"],
        "detector",
        "v2_64",
    ),
    ("v2_baseline_cnn", Path("configs/v2_baseline_cnn.yaml"), [], "baseline", "v2_64"),
    ("v2_baseline_vit_sup", Path("configs/v2_baseline_vit_sup.yaml"), [], "baseline", "v2_64"),
]

V2_CORRUPTIONS: list[str] = [
    "v2_jpeg90",
    "v2_jpeg75",
    "v2_jpeg50",
    "v2_blur10",
    "v2_resize_rt",
    "v2_h264_crf28",
]


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    valid: list[dict[str, str]] = []
    for r in rows:
        rel = Path(r["path"])
        p = rel if rel.is_absolute() else ROOT / rel
        if not p.exists():
            raise FileNotFoundError(p)
        valid.append(r)
    return valid


def _load_v2_thresholds(weights_dir: Path, model_name: str) -> tuple[float, float, float]:
    """Return (tuned_thr, val_fpr5_thr, active_fpr5_thr) from `<model>_thresholds.json`."""
    thr_path = weights_dir / f"{model_name}_thresholds.json"
    if not thr_path.exists():
        return 0.5, 0.5, 0.5
    data = json.loads(thr_path.read_text(encoding="utf-8"))
    tuned = float(data.get("val_best_f1_threshold", 0.5))
    val_fpr5 = float(data.get("val_fpr5_threshold", tuned))
    rec_fpr5 = float(data.get("recommended_fpr5_threshold", val_fpr5))
    return tuned, val_fpr5, rec_fpr5


def _apply_fullres_corruption(
    rgb: Image.Image,
    spec: str | None,
    device: torch.device | None = None,
) -> Image.Image:
    if spec is None:
        return rgb
    if spec == "v2_jpeg90":
        return apply_pil_jpeg(rgb, quality=90)
    if spec == "v2_jpeg75":
        return apply_pil_jpeg(rgb, quality=75)
    if spec == "v2_jpeg50":
        return apply_pil_jpeg(rgb, quality=50)
    if spec == "v2_resize_rt":
        w, h = rgb.size
        down_w = max(32, int(round(w * 0.5)))
        down_h = max(32, int(round(h * 0.5)))
        small = rgb.resize((down_w, down_h), resample=Image.Resampling.BICUBIC)
        return small.resize((w, h), resample=Image.Resampling.BICUBIC)
    if spec == "v2_h264_crf28":
        return apply_h264_single_frame(rgb, crf=28)
    if spec == "v2_blur10":
        if device is not None and device.type == "cuda":
            try:
                arr = np.asarray(rgb, dtype=np.float32) / 255.0
                x = torch.from_numpy(arr).permute(2, 0, 1).to(device)
                with torch.no_grad():
                    b = gaussian_blur_dft(x, sigma=1.0).permute(1, 2, 0).cpu().numpy()
                u8 = np.clip(np.round(b * 255.0), 0.0, 255.0).astype(np.uint8)
                return Image.fromarray(u8, mode="RGB")
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
        return apply_dft_gaussian_blur(rgb, sigma=1.0)
    raise ValueError(f"Unknown v2 corruption spec: {spec}")


def _prepare_single_eval_sample(args: tuple[int, dict[str, str], str | None, int, bool, int]) -> tuple[np.ndarray, np.ndarray]:
    idx, row, corruption, n_crops, resize_only_v2, seed = args
    rel = Path(row["path"])
    img_path = rel if rel.is_absolute() else ROOT / rel
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        if corruption is not None:
            rgb = _apply_fullres_corruption(rgb, corruption, device=None)

        # Legacy 32x32 center-cropped/resized input for old v1 baseline comparison
        w, h = rgb.size
        if w != h:
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            sq = rgb.crop((left, top, left + side, top + side))
        else:
            sq = rgb
        img32 = sq.resize((32, 32), resample=Image.Resampling.BICUBIC) if sq.size != (32, 32) else sq
        arr32 = np.asarray(img32, dtype=np.uint8).transpose(2, 0, 1)  # (3, 32, 32)

        # v2 64x64 input: native multi-crop texture OR deterministic whole-resize
        if resize_only_v2:
            c64 = resize_whole(rgb, size=64, rng=random.Random(seed), train=False)
            arr64 = np.asarray(c64, dtype=np.uint8).transpose(2, 0, 1)[None, ...]  # (1, 3, 64, 64)
        else:
            crops = native_crops(
                rgb,
                n=n_crops,
                size=64,
                rng=random.Random(seed),
                mode="texture",
            )
            arr64 = np.stack([np.asarray(c, dtype=np.uint8).transpose(2, 0, 1) for c in crops], axis=0)
    return arr32, arr64


def _prepare_chunk_tensors(
    rows: list[dict[str, str]],
    offset: int,
    corruption: str | None,
    n_crops: int,
    resize_only_v2: bool,
    seed: int,
    device: torch.device,
    workers: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if corruption == "v2_blur10":
        # Run DFT blur cleanly on GPU sequentially (~1.5s for 2,600 images) to avoid huge CPU matmuls.
        arr32_list: list[np.ndarray] = []
        arr64_list: list[np.ndarray] = []
        for local_i, row in enumerate(tqdm(rows, desc="Preparing v2_blur10 chunk", leave=False)):
            idx = offset + local_i
            rel = Path(row["path"])
            with Image.open(rel if rel.is_absolute() else ROOT / rel) as im:
                rgb = _apply_fullres_corruption(im.convert("RGB"), "v2_blur10", device=device)
            w, h = rgb.size
            if w != h:
                side = min(w, h)
                sq = rgb.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
            else:
                sq = rgb
            img32 = sq.resize((32, 32), resample=Image.Resampling.BICUBIC) if sq.size != (32, 32) else sq
            arr32_list.append(np.asarray(img32, dtype=np.uint8).transpose(2, 0, 1))
            if resize_only_v2:
                c64 = resize_whole(rgb, size=64, rng=random.Random(seed), train=False)
                arr64_list.append(np.asarray(c64, dtype=np.uint8).transpose(2, 0, 1)[None, ...])
            else:
                crops = native_crops(rgb, n=n_crops, size=64, rng=random.Random(seed), mode="texture")
                arr64_list.append(np.stack([np.asarray(c, dtype=np.uint8).transpose(2, 0, 1) for c in crops], axis=0))
        return torch.from_numpy(np.stack(arr32_list, axis=0)), torch.from_numpy(np.stack(arr64_list, axis=0))

    tasks = [
        (offset + i, r, corruption, n_crops, resize_only_v2, seed)
        for i, r in enumerate(rows)
    ]
    max_w = 4 if corruption == "v2_h264_crf28" else workers
    arr32_list = []
    arr64_list = []
    desc = f"Preparing {corruption or 'clean'} chunk"
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        for a32, a64 in tqdm(pool.map(_prepare_single_eval_sample, tasks), total=len(tasks), desc=desc, leave=False):
            arr32_list.append(a32)
            arr64_list.append(a64)
    return torch.from_numpy(np.stack(arr32_list, axis=0)), torch.from_numpy(np.stack(arr64_list, axis=0))


@torch.no_grad()
def _score_chunk_for_model(
    model: torch.nn.Module,
    mode: str,
    x32_u8: torch.Tensor,
    x64_u8: torch.Tensor,
    agg_mode: str,
    device: torch.device,
    amp_ctx_factory: Any,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = x32_u8.shape[0]
    logits_out: list[np.ndarray] = []
    if mode == "legacy32":
        bs = 256
        for start in range(0, n, bs):
            xb = x32_u8[start : start + bs].to(device, non_blocking=True).float() / 255.0
            with amp_ctx_factory():
                lg = model(xb).float().reshape(-1)
            logits_out.append(lg.cpu().numpy())
    else:
        k_crops = x64_u8.shape[1]
        bs = max(8, 256 // max(1, k_crops))
        for start in range(0, n, bs):
            sub = x64_u8[start : start + bs]  # (b, K, 3, 64, 64)
            b = sub.shape[0]
            flat = sub.reshape(b * k_crops, 3, 64, 64).to(device, non_blocking=True).float() / 255.0
            with amp_ctx_factory():
                crop_lg = model(flat).float().reshape(b, k_crops)
            img_lg = aggregate_logits_batch(crop_lg, mode=agg_mode)
            logits_out.append(img_lg.cpu().numpy())

    logits_np = np.concatenate(logits_out, axis=0).astype(np.float64)
    probs_np = (1.0 / (1.0 + np.exp(-np.clip(logits_np, -40.0, 40.0)))).astype(np.float64)
    return probs_np, logits_np


def _compute_safe_subset_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tuned_thr: float,
    fpr5_thr: float,
    n_boot: int,
    seed: int,
) -> dict[str, float | int]:
    """Compute binary metrics cleanly even on single-class subsets (e.g., coco_val2017 or realworld)."""
    has_pos = bool(np.any(y_true == 1))
    has_neg = bool(np.any(y_true == 0))
    if has_pos and has_neg:
        m = compute_binary_metrics(y_true, y_prob, tuned_threshold=tuned_thr, fpr5_threshold=fpr5_thr)
        _, auc_lo, auc_hi = bootstrap_ci(y_true, y_prob, roc_auc_score_manual, n_boot=n_boot, seed=seed)
        _, acc_lo, acc_hi = bootstrap_ci(
            y_true,
            y_prob,
            lambda yt, yp: accuracy_score_manual(yt, (yp >= 0.5).astype(np.int64)),
            n_boot=n_boot,
            seed=seed,
        )
        mean_real = float(np.mean(y_prob[y_true == 0]))
        mean_fake = float(np.mean(y_prob[y_true == 1]))
        return {
            **m,
            "auc_ci_low": float(auc_lo),
            "auc_ci_high": float(auc_hi),
            "acc_05_ci_low": float(acc_lo),
            "acc_05_ci_high": float(acc_hi),
            "mean_prob_real": mean_real,
            "mean_prob_fake": mean_fake,
        }

    pred_05 = (y_prob >= 0.5).astype(np.int64)
    pred_fpr5 = (y_prob >= fpr5_thr).astype(np.int64)
    acc_05 = accuracy_score_manual(y_true, pred_05)
    if has_neg:
        actual_fpr = float(np.mean(pred_fpr5))
        tpr = float("nan")
        mean_real = float(np.mean(y_prob))
        mean_fake = float("nan")
    else:
        actual_fpr = float("nan")
        tpr = float(np.mean(pred_fpr5))
        mean_real = float("nan")
        mean_fake = float(np.mean(y_prob))

    return {
        "n_samples": int(len(y_true)),
        "roc_auc": float("nan"),
        "auc_ci_low": float("nan"),
        "auc_ci_high": float("nan"),
        "ap": float("nan"),
        "acc_05": float(acc_05),
        "acc_05_ci_low": float("nan"),
        "acc_05_ci_high": float("nan"),
        "tuned_threshold": float(tuned_thr),
        "acc_tuned": float(accuracy_score_manual(y_true, (y_prob >= tuned_thr).astype(np.int64))),
        "precision_tuned": float("nan"),
        "recall_tuned": float("nan"),
        "f1_tuned": float("nan"),
        "fpr5_threshold": float(fpr5_thr),
        "tpr_at_fpr5": float(tpr),
        "actual_fpr": float(actual_fpr),
        "tn": int(np.sum((y_true == 0) & (y_prob < tuned_thr))),
        "fp": int(np.sum((y_true == 0) & (y_prob >= tuned_thr))),
        "fn": int(np.sum((y_true == 1) & (y_prob < tuned_thr))),
        "tp": int(np.sum((y_true == 1) & (y_prob >= tuned_thr))),
        "mean_prob_real": mean_real,
        "mean_prob_fake": mean_fake,
    }


def _plot_v2_corruption_bars(metrics_df: pd.DataFrame, out_dir: Path, sets_order: list[str]) -> None:
    models = ["detector_clean", "detector_robust", "v2_detector_ft", "v2_detector", "v2_baseline_cnn"]
    present = [m for m in models if (metrics_df["model"] == m).any()]
    sets = [s for s in sets_order if (metrics_df["test_set"] == s).any()]
    if not present or not sets:
        return

    for col, ylabel, ylim, fname in [
        ("roc_auc", "ROC-AUC (16-crop native v2 / 32px v1)", (0.4, 1.0), "v2_corruption_auc.png"),
        ("actual_fpr", "False Positive Rate at calibrated 5%-FPR thr", (0.0, 0.8), "v2_corruption_fpr.png"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 5))
        x = np.arange(len(sets))
        width = 0.8 / len(present)
        for i, m in enumerate(present):
            vals = []
            for s in sets:
                sub = metrics_df[(metrics_df["model"] == m) & (metrics_df["test_set"] == s)]
                v = float(sub.iloc[0][col]) if not sub.empty else float("nan")
                vals.append(0.0 if np.isnan(v) else v)
            ax.bar(x + (i - (len(present) - 1) / 2) * width, vals, width=width, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(sets, rotation=20, ha="right")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(f"v2 Evaluation Across Clean & Full-Res Corruptions ({col})")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, ncol=2)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=200)
        plt.close(fig)


def _run_v2_eval(args: argparse.Namespace) -> None:
    base_cfg = load_config(Path("configs/v2_detector.yaml"), overrides=args.override)
    seed_everything(base_cfg.project.seed)
    device = resolve_device(base_cfg.project.device)
    amp_ctx_factory, _ = setup_amp(device, base_cfg.project.amp_dtype)

    csv_dir = Path(base_cfg.data.csv_dir)
    results_dir = Path(base_cfg.project.results_dir)
    pred_dir = results_dir / "predictions"
    fig_dir = results_dir / "figures"
    pred_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics_v2_csv = results_dir / "metrics_v2.csv"
    breakdown_csv = results_dir / "metrics_v2_breakdown.csv"
    mcnemar_csv = results_dir / "mcnemar_v2.csv"
    # Publish only after a complete sweep, so an interrupted evaluation keeps the last report.
    final_metrics, final_breakdown = metrics_v2_csv, breakdown_csv
    metrics_v2_csv = final_metrics.with_suffix(".partial")
    breakdown_csv = final_breakdown.with_suffix(".partial")
    metrics_v2_csv.unlink(missing_ok=True)
    breakdown_csv.unlink(missing_ok=True)

    n_crops = int(getattr(base_cfg.infer, "n_crops", 16))
    agg_mode = str(getattr(base_cfg.infer, "agg", "trimmed_mean"))

    # 1. Load old 32px validation set once for legacy model thresholds
    legacy_val_path = csv_dir / "val.csv"
    legacy_val_loader = (
        load_eval_tensor_loader(legacy_val_path, 32, batch_size=256, workers=4)
        if legacy_val_path.exists()
        else None
    )

    loaded_models: dict[str, tuple[torch.nn.Module, Config, str, float, float, float]] = {}
    for model_name, cfg_path, m_overrides, kind, mode in V2_EVAL_MODEL_SPECS:
        cfg = load_config(cfg_path, overrides=[*m_overrides, *args.override])
        ckpt_path = Path(cfg.project.weights_dir) / f"{model_name}_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(ckpt_path)
        model = load_trained_model(cfg, kind, ckpt_path, device)
        if mode == "legacy32":
            if legacy_val_loader is not None:
                yv, pv = predict_probs(model, legacy_val_loader, device, amp_ctx_factory)
                tuned_thr, fpr5_thr = find_val_thresholds(yv, pv, fpr_target=0.05)
                val_fpr5_thr = fpr5_thr
            else:
                tuned_thr, val_fpr5_thr, fpr5_thr = 0.5, 0.5, 0.5
        else:
            tuned_thr, val_fpr5_thr, fpr5_thr = _load_v2_thresholds(Path(cfg.project.weights_dir), model_name)
        loaded_models[model_name] = (model, cfg, mode, tuned_thr, val_fpr5_thr, fpr5_thr)
        print(
            f"Loaded [{model_name:24s}] mode={mode:8s} | tuned={tuned_thr:.4f} "
            f"| val_fpr5={val_fpr5_thr:.4f} | active_fpr5={fpr5_thr:.4f}",
            flush=True,
        )
    del legacy_val_loader

    # 2. Define evaluation sets: (set_name, csv_name, corruption_spec, resize_only_v2, max_rows)
    eval_sets: list[tuple[str, str, str | None, bool, int]] = [
        ("v2_test", "v2_test.csv", None, False, 0),
        ("v2_unseen", "v2_unseen_eval.csv", None, False, 0),
        ("cifake_up", "test.csv", None, True, 0),
        ("v2_calib", "v2_calib.csv", None, False, 0),
        ("realworld_all", "realworld_all.csv", None, False, 0),
        ("realworld_test", "realworld_test.csv", None, False, 0),
    ]
    if not args.skip_corruptions:
        for spec in V2_CORRUPTIONS:
            eval_sets.append((spec, "v2_test.csv", spec, False, int(args.max_corrupt)))

    preds_store: dict[str, dict[str, dict[str, Any]]] = {}
    breakdown_rows: list[dict[str, Any]] = []
    v2_test_meta_df: pd.DataFrame | None = None

    for set_name, csv_name, corr_spec, resize_only_v2, max_rows in eval_sets:
        rows = _read_csv_rows(csv_dir / csv_name)
        if not rows:
            if set_name in ("v2_test","v2_unseen"):
                raise ValueError(f"Missing evaluation rows for {set_name}")
            print(f"[EMPTY / MISSING] {set_name} ({csv_name}): 0 valid rows.", flush=True)
            continue
        if max_rows > 0 and len(rows) > max_rows:
            rng = np.random.default_rng(base_cfg.project.seed)
            idx_sel = np.sort(rng.choice(len(rows), size=max_rows, replace=False))
            rows = [rows[int(i)] for i in idx_sel]

        meta_df = pd.DataFrame(rows)
        meta_df["label"] = meta_df["label"].astype(int)
        if "domain" not in meta_df.columns:
            meta_df["domain"] = set_name
        if "source" not in meta_df.columns:
            meta_df["source"] = set_name
        if "generator" not in meta_df.columns:
            meta_df["generator"] = np.where(meta_df["label"] == 1, "fake", "real")
        if "split" not in meta_df.columns:
            meta_df["split"] = set_name
        if set_name == "v2_test":
            v2_test_meta_df = meta_df

        y_true = meta_df["label"].to_numpy(dtype=np.int64)
        n_total = len(rows)
        eff_k = 1 if resize_only_v2 else n_crops
        chunk_sz = 256 if eff_k > 1 else 2048

        model_probs: dict[str, list[np.ndarray]] = {m: [] for m in loaded_models}
        model_logits: dict[str, list[np.ndarray]] = {m: [] for m in loaded_models}

        inputs = input_key(ROOT, rows)
        cache_keys = {
            m: fingerprint([Path(c.project.weights_dir) / f"{m}_best.pt", Path(__file__),
                            *sorted((ROOT/"spai_mini").glob("*.py"))],
                           [inputs, c.to_dict(), corr_spec, eff_k, agg_mode, resize_only_v2])
            for m, (_, c, *rest) in loaded_models.items()
        }
        all_cached = bool(args.skip_existing) and all(
            validated_cache(pred_dir / f"{m}_{set_name}.npz", cache_keys[m], y_true)
            for m in loaded_models
        )
        if all_cached:
            for m in loaded_models:
                with np.load(pred_dir / f"{m}_{set_name}.npz") as cached:
                    model_probs[m] = [cached["y_prob"]]
                    model_logits[m] = [cached["y_logit"]]
        else:
            print(f"\n=== Evaluating `{set_name}` (n={n_total}, K={eff_k}, corr={corr_spec}) ===", flush=True)
            for start in range(0, n_total, chunk_sz):
                chunk_rows = rows[start : start + chunk_sz]
                x32_u8, x64_u8 = _prepare_chunk_tensors(
                    chunk_rows,
                    offset=start,
                    corruption=corr_spec,
                    n_crops=eff_k,
                    resize_only_v2=resize_only_v2,
                    seed=base_cfg.project.seed,
                    device=device,
                )
                for model_name, (model, _cfg, mode, _t1, _t2, _t3) in loaded_models.items():
                    pr, lg = _score_chunk_for_model(
                        model, mode, x32_u8, x64_u8, agg_mode=agg_mode, device=device, amp_ctx_factory=amp_ctx_factory
                    )
                    model_probs[model_name].append(pr)
                    model_logits[model_name].append(lg)
                del x32_u8, x64_u8

        preds_store[set_name] = {}
        for model_name, (_model, _cfg, _mode, tuned_thr, _val_fpr5, active_fpr5) in loaded_models.items():
            y_prob = np.concatenate(model_probs[model_name], axis=0)
            y_logit = np.concatenate(model_logits[model_name], axis=0)
            preds_store[set_name][model_name] = {
                "y_true": y_true,
                "y_prob": y_prob,
                "y_logit": y_logit,
                "fpr5_thr": active_fpr5,
            }

            # Save per-image predictions CSV + NPZ
            pred_csv_df = meta_df[["path", "label", "domain", "source", "generator", "split"]].copy()
            pred_csv_df["logit"] = np.round(y_logit, 6)
            pred_csv_df["prob"] = np.round(y_prob, 6)
            pred_csv_df["pred_fpr5"] = (y_prob >= active_fpr5).astype(np.int64)
            u_low, u_high = uncertainty_band(_cfg, active_fpr5)
            pred_csv_df["outcome"] = np.where(
                y_prob > u_high, "fake", np.where(y_prob < u_low, "real", "uncertain")
            )
            pred_csv_df.to_csv(pred_dir / f"{model_name}_{set_name}.csv", index=False)
            np.savez(
                pred_dir / f"{model_name}_{set_name}.npz",
                cache_key=cache_keys[model_name], ids=meta_df["path"].to_numpy(str),
                y_true=y_true,
                y_prob=y_prob,
                y_logit=y_logit,
                tuned_threshold=np.array([tuned_thr]),
                fpr5_threshold=np.array([active_fpr5]),
            )

            m_overall = _compute_safe_subset_metrics(
                y_true, y_prob, tuned_thr, active_fpr5, n_boot=args.n_boot, seed=base_cfg.project.seed
            )
            row_out = {"model": model_name, "test_set": set_name, **m_overall}
            upsert_metrics_row(metrics_v2_csv, row_out)
            auc_str = (
                f"{m_overall['roc_auc']:.4f} [{m_overall['auc_ci_low']:.4f},{m_overall['auc_ci_high']:.4f}]"
                if not np.isnan(m_overall["roc_auc"])
                else "nan"
            )
            print(
                f"  [{model_name:23s} | {set_name:14s}] AUC={auc_str:24s} | "
                f"TPR@5%={m_overall['tpr_at_fpr5']:.4f} | FPR={m_overall['actual_fpr']:.4f} | "
                f"meanP(R/F)={m_overall['mean_prob_real']:.3f}/{m_overall['mean_prob_fake']:.3f}",
                flush=True,
            )

            # Detailed per-domain & per-generator breakdown on v2_test and v2_unseen
            if set_name == "v2_test":
                for dom in sorted(meta_df["domain"].unique()):
                    dm = (meta_df["domain"] == dom).to_numpy()
                    bm = _compute_safe_subset_metrics(
                        y_true[dm], y_prob[dm], tuned_thr, active_fpr5, n_boot=args.n_boot, seed=base_cfg.project.seed
                    )
                    breakdown_rows.append({"model": model_name, "test_set": set_name, "slice": f"domain:{dom}", **bm})
                    real_idx = np.flatnonzero(dm & (y_true == 0))
                    for gen in sorted(meta_df.loc[dm & (meta_df["label"] == 1), "generator"].unique()):
                        fake_idx = np.flatnonzero(dm & (meta_df["generator"] == gen))
                        comb = np.concatenate([real_idx, fake_idx])
                        gm = _compute_safe_subset_metrics(
                            y_true[comb], y_prob[comb], tuned_thr, active_fpr5, n_boot=args.n_boot, seed=base_cfg.project.seed
                        )
                        breakdown_rows.append({"model": model_name, "test_set": set_name, "slice": f"gen:{gen}", **gm})
            elif set_name == "v2_unseen":
                # 1. COCO reals alone (FPR) + scenes unseen vs coco_val2017 reals
                coco_idx = np.flatnonzero(meta_df["source"] == "coco_val2017")
                if len(coco_idx) > 0:
                    cm = _compute_safe_subset_metrics(
                        y_true[coco_idx], y_prob[coco_idx], tuned_thr, active_fpr5, n_boot=args.n_boot, seed=base_cfg.project.seed
                    )
                    breakdown_rows.append({"model": model_name, "test_set": set_name, "slice": "source:coco_val2017_real", **cm})
                    scene_fakes = np.flatnonzero((meta_df["domain"] == "scenes") & (y_true == 1))
                    if len(scene_fakes) > 0:
                        comb = np.concatenate([coco_idx, scene_fakes])
                        sm = _compute_safe_subset_metrics(
                            y_true[comb], y_prob[comb], tuned_thr, active_fpr5, n_boot=args.n_boot, seed=base_cfg.project.seed
                        )
                        breakdown_rows.append({"model": model_name, "test_set": set_name, "slice": "domain:scenes_vs_coco", **sm})
                    for sgen in sorted(meta_df.loc[(meta_df["domain"] == "scenes") & (meta_df["label"] == 1), "generator"].unique()):
                        sidx = np.flatnonzero(meta_df["generator"] == sgen)
                        if len(sidx) >= 20:
                            comb = np.concatenate([coco_idx, sidx])
                            sgm = _compute_safe_subset_metrics(
                                y_true[comb], y_prob[comb], tuned_thr, active_fpr5, n_boot=args.n_boot, seed=base_cfg.project.seed
                            )
                            breakdown_rows.append({"model": model_name, "test_set": set_name, "slice": f"gen:{sgen}_vs_coco", **sgm})

                # 2. Mixed unseen sources that carry their own reals
                for src in ("openfake_reddit", "aigc_benchmark"):
                    smask = (meta_df["source"] == src).to_numpy()
                    if np.any(smask):
                        bm = _compute_safe_subset_metrics(
                            y_true[smask], y_prob[smask], tuned_thr, active_fpr5, n_boot=args.n_boot, seed=base_cfg.project.seed
                        )
                        breakdown_rows.append({"model": model_name, "test_set": set_name, "slice": f"source:{src}", **bm})

                # 3. Unseen faces paired against v2_test faces reals
                if v2_test_meta_df is not None and "v2_test" in preds_store and model_name in preds_store["v2_test"]:
                    t_reals = (v2_test_meta_df["domain"] == "faces") & (v2_test_meta_df["label"] == 0)
                    r_y = preds_store["v2_test"][model_name]["y_true"][t_reals.to_numpy()]
                    r_p = preds_store["v2_test"][model_name]["y_prob"][t_reals.to_numpy()]
                    for fgen in ("face_stylegan3_unseen", "face_frontier_collage_unseen"):
                        fmask = (meta_df["generator"] == fgen).to_numpy()
                        if np.any(fmask):
                            comb_y = np.concatenate([r_y, y_true[fmask]])
                            comb_p = np.concatenate([r_p, y_prob[fmask]])
                            fm = _compute_safe_subset_metrics(
                                comb_y, comb_p, tuned_thr, active_fpr5, n_boot=args.n_boot, seed=base_cfg.project.seed
                            )
                            breakdown_rows.append(
                                {"model": model_name, "test_set": set_name, "slice": f"gen:{fgen}_vs_v2test_faces", **fm}
                            )

    if breakdown_rows:
        pd.DataFrame(breakdown_rows).to_csv(breakdown_csv, index=False)

    # 3. McNemar tests: new v2 models vs old 32px models
    mc_rows: list[dict[str, Any]] = []
    for set_name, model_dict in preds_store.items():
        for new_m in ("v2_detector_ft", "v2_detector", "v2_baseline_cnn"):
            if new_m not in model_dict:
                continue
            for old_m in ("detector_clean", "detector_robust"):
                if old_m not in model_dict:
                    continue
                yt = model_dict[new_m]["y_true"]
                np_prob = model_dict[new_m]["y_prob"]
                op_prob = model_dict[old_m]["y_prob"]
                if len(yt) < 2:
                    continue
                for op_tag, thr_n, thr_o in (
                    ("p05", 0.5, 0.5),
                    ("fpr5", model_dict[new_m]["fpr5_thr"], model_dict[old_m]["fpr5_thr"]),
                ):
                    pn = (np_prob >= thr_n).astype(np.int64)
                    po = (op_prob >= thr_o).astype(np.int64)
                    mc = mcnemar_test(yt, po, pn)
                    mc_rows.append(
                        {
                            "test_set": set_name,
                            "operating_point": op_tag,
                            "old_model": old_m,
                            "new_model": new_m,
                            "old_acc": accuracy_score_manual(yt, po),
                            "new_acc": accuracy_score_manual(yt, pn),
                            "b_old_only": int(mc["b"]),
                            "c_new_only": int(mc["c"]),
                            "chi2_stat": mc["statistic"],
                            "p_value": mc["p_value"],
                        }
                    )
    mc_df = pd.DataFrame(mc_rows)
    if not mc_df.empty:
        mc_df.to_csv(mcnemar_csv, index=False)

    # 4. Plots
    v2_plot_models = [
        "detector_clean",
        "detector_robust",
        "baseline_cnn",
        "v2_detector_ft",
        "v2_detector",
        "v2_detector_no_bandlimit",
        "v2_baseline_cnn",
        "v2_baseline_vit_sup",
    ]
    for s_tag, title in [
        ("v2_test", "v2_test (16-crop native v2 vs 32px v1)"),
        ("v2_unseen", "v2_unseen Held-out Generators & COCO"),
        ("cifake_up", "CIFAKE Upscaled Comparison"),
    ]:
        plot_roc_hypothesis_test(pred_dir, s_tag, v2_plot_models, fig_dir / f"v2_roc_{s_tag}.png", title)

    if metrics_v2_csv.exists():
        m_df = pd.read_csv(metrics_v2_csv)
        _plot_v2_corruption_bars(m_df, fig_dir, ["v2_test", *V2_CORRUPTIONS])

        sum_lines = ["# Section 8 Evaluation Summary (v2 Native 64px vs Old 32px)", ""]
        for s_name in ["v2_test", "v2_unseen", "cifake_up", "realworld_test", "v2_calib", "realworld_all", *V2_CORRUPTIONS]:
            sub = m_df[m_df["test_set"] == s_name]
            if sub.empty:
                continue
            sum_lines.extend(
                [
                    f"## `{s_name}` (n = {int(sub.iloc[0]['n_samples'])})",
                    "",
                    "| Model | ROC-AUC (95% CI) | AP | Acc@0.5 | TPR@thr | FPR@thr | mean P(real/fake) |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for _, r in sub.iterrows():
                m_name = str(r["model"])
                auc_s = (
                    f"**{r['roc_auc']:.4f}** `[{r['auc_ci_low']:.4f}, {r['auc_ci_high']:.4f}]`"
                    if not pd.isna(r["roc_auc"])
                    else "nan"
                )
                ap_s = f"{r['ap']:.4f}" if not pd.isna(r["ap"]) else "nan"
                tpr_s = f"{r['tpr_at_fpr5']:.4f}" if not pd.isna(r["tpr_at_fpr5"]) else "nan"
                fpr_s = f"{r['actual_fpr']:.4f}" if not pd.isna(r["actual_fpr"]) else "nan"
                mr_val, mf_val = float("nan"), float("nan")
                if s_name in preds_store and m_name in preds_store[s_name]:
                    st = preds_store[s_name][m_name]
                    yt_st, yp_st = st["y_true"], st["y_prob"]
                    if np.any(yt_st == 0):
                        mr_val = float(np.mean(yp_st[yt_st == 0]))
                    if np.any(yt_st == 1):
                        mf_val = float(np.mean(yp_st[yt_st == 1]))
                mr = f"{mr_val:.3f}" if not np.isnan(mr_val) else "nan"
                mf = f"{mf_val:.3f}" if not np.isnan(mf_val) else "nan"
                sum_lines.append(
                    f"| `{m_name}` | {auc_s} | {ap_s} | {r['acc_05']:.4f} | {tpr_s} | {fpr_s} | {mr} / {mf} |"
                )
            sum_lines.append("")

        if breakdown_csv.exists():
            b_df = pd.read_csv(breakdown_csv)
            sum_lines.extend(["## Domain & Generator Breakdowns", ""])
            for s_name in ("v2_test", "v2_unseen"):
                bsub = b_df[b_df["test_set"] == s_name]
                if bsub.empty:
                    continue
                sum_lines.extend(
                    [
                        f"### `{s_name}` Breakdown",
                        "",
                        "| Model | Slice | n | ROC-AUC (95% CI) | TPR@thr | FPR@thr |",
                        "| --- | --- | --- | --- | --- | --- |",
                    ]
                )
                for _, r in bsub.iterrows():
                    auc_s = (
                        f"{r['roc_auc']:.4f} `[{r['auc_ci_low']:.4f}, {r['auc_ci_high']:.4f}]`"
                        if not pd.isna(r["roc_auc"])
                        else "nan"
                    )
                    tpr_s = f"{r['tpr_at_fpr5']:.4f}" if not pd.isna(r["tpr_at_fpr5"]) else "nan"
                    fpr_s = f"{r['actual_fpr']:.4f}" if not pd.isna(r["actual_fpr"]) else "nan"
                    sum_lines.append(
                        f"| `{r['model']}` | `{r['slice']}` | {int(r['n_samples'])} | {auc_s} | {tpr_s} | {fpr_s} |"
                    )
                sum_lines.append("")

        if not mc_df.empty:
            sum_lines.extend(
                [
                    "## McNemar's Tests (New v2 vs Old v1)",
                    "",
                    "| Test Set | Op Point | Old Model | New Model | Old Acc | New Acc | b (Old only) | c (New only) | Stat | p-value |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for _, r in mc_df.iterrows():
                sum_lines.append(
                    f"| `{r['test_set']}` | `{r['operating_point']}` | `{r['old_model']}` | `{r['new_model']}` | "
                    f"{r['old_acc']:.4f} | {r['new_acc']:.4f} | {int(r['b_old_only'])} | {int(r['c_new_only'])} | "
                    f"{r['chi2_stat']:.2f} | `{r['p_value']:.3e}` |"
                )
            sum_lines.append("")

        metrics_v2_csv.replace(final_metrics)
        if breakdown_csv.exists():
            breakdown_csv.replace(final_breakdown)
        (results_dir / "results_v2_summary.md").write_text("\n".join(sum_lines), encoding="utf-8")

    print(f"\n[v2 Eval Complete] Metrics -> {metrics_v2_csv}, Breakdown -> {breakdown_csv}, McNemar -> {mcnemar_csv}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate models (legacy 32px CIFAKE or --v2 native 64px suite).")
    parser.add_argument("--config", type=Path, default=Path("configs/detector_clean.yaml"))
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples for 95% CIs.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip (model, test_set) if .npz exists (legacy mode).")
    parser.add_argument("--v2", action="store_true", help="Run full Section 8 native 64px vs legacy 32px evaluation.")
    parser.add_argument("--skip-corruptions", action="store_true", help="Skip corruption sweeps in --v2 mode.")
    parser.add_argument("--max-corrupt", type=int, default=0, help="Optional cap on images per v2 corruption (0 = all).")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.v2:
        _run_v2_eval(args)
        return

    base_cfg = load_config(args.config, overrides=args.override)
    seed_everything(base_cfg.project.seed)
    device = resolve_device(base_cfg.project.device)
    amp_ctx_factory, _ = setup_amp(device, base_cfg.project.amp_dtype)

    csv_dir = Path(base_cfg.data.csv_dir)
    results_dir = Path(base_cfg.project.results_dir)
    metrics_csv = results_dir / "metrics.csv"
    pred_dir = results_dir / "predictions"
    fig_dir = results_dir / "figures"
    pred_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load all available models and compute validation thresholds once
    workers = max(4, base_cfg.data.num_workers * 2)
    val_loader = load_eval_tensor_loader(
        csv_dir / "val.csv", base_cfg.data.image_size, base_cfg.train.batch_size, workers=workers
    )

    loaded_models: dict[str, tuple[torch.nn.Module, Config, float, float]] = {}
    for model_name, cfg_path, overrides, kind in MODEL_SPECS:
        cfg = load_config(cfg_path, overrides=[*overrides, *args.override])
        ckpt_path = Path(cfg.project.weights_dir) / f"{model_name}_best.pt"
        if not ckpt_path.exists():
            print(f"Skipping {model_name}: missing checkpoint {ckpt_path}")
            continue
        model = load_trained_model(cfg, kind, ckpt_path, device)
        y_val, p_val = predict_probs(model, val_loader, device, amp_ctx_factory)
        tuned_thr, fpr5_thr = find_val_thresholds(y_val, p_val, fpr_target=0.05)
        loaded_models[model_name] = (model, cfg, tuned_thr, fpr5_thr)
        print(f"Loaded [{model_name}] | val tuned_thr={tuned_thr:.4f}, fpr5_thr={fpr5_thr:.4f}")
    del val_loader

    # 2. Load each test set once into RAM and evaluate all models in a fast GPU sweep
    for set_name, csv_name in TEST_SETS:
        csv_path = csv_dir / csv_name
        if not csv_path.exists():
            continue

        rows = _read_csv_rows(csv_path)
        ids = np.array([r["path"] for r in rows])
        labels = np.array([int(r["label"]) for r in rows])
        inputs = input_key(ROOT, rows)
        test_loader = None
        for model_name, (model, cfg, tuned_thr, fpr5_thr) in loaded_models.items():
            npz_path = pred_dir / f"{model_name}_{set_name}.npz"
            cache_key = fingerprint([Path(cfg.project.weights_dir) / f"{model_name}_best.pt",
                                     Path(__file__), *sorted((ROOT/"spai_mini").glob("*.py"))],
                                    [inputs, cfg.to_dict(), tuned_thr, fpr5_thr])
            if args.skip_existing and validated_cache(npz_path, cache_key, labels):
                with np.load(npz_path) as d:
                    y_true, y_prob = d["y_true"], d["y_prob"]
            else:
                if test_loader is None:
                    test_loader = load_eval_tensor_loader(csv_path, base_cfg.data.image_size, base_cfg.train.batch_size, workers=workers)
                y_true, y_prob = predict_probs(model, test_loader, device, amp_ctx_factory)
                np.savez(
                    npz_path,
                    cache_key=cache_key, ids=ids,
                    y_true=y_true,
                    y_prob=y_prob,
                    tuned_threshold=np.array([tuned_thr]),
                    fpr5_threshold=np.array([fpr5_thr]),
                )

            m = compute_binary_metrics(y_true, y_prob, tuned_threshold=tuned_thr, fpr5_threshold=fpr5_thr)
            _, auc_lo, auc_hi = bootstrap_ci(
                y_true, y_prob, roc_auc_score_manual, n_boot=args.n_boot, seed=cfg.project.seed
            )
            _, acc_lo, acc_hi = bootstrap_ci(
                y_true,
                y_prob,
                lambda yt, yp: accuracy_score_manual(yt, (yp >= 0.5).astype(np.int64)),
                n_boot=args.n_boot,
                seed=cfg.project.seed,
            )
            row = {
                "model": model_name,
                "test_set": set_name,
                **m,
                "auc_ci_low": auc_lo,
                "auc_ci_high": auc_hi,
                "acc_05_ci_low": acc_lo,
                "acc_05_ci_high": acc_hi,
            }
            upsert_metrics_row(metrics_csv, row)
            print(
                f"  [{model_name} | {set_name}] AUC={m['roc_auc']:.4f} [{auc_lo:.4f}, {auc_hi:.4f}] "
                f"| Acc@0.5={m['acc_05']:.4f} | TPR@5%={m['tpr_at_fpr5']:.4f}"
            )
        del test_loader

    mcnemar_df = run_mcnemar_comparisons(pred_dir, results_dir, ref_model="detector_clean")
    metrics_df = pd.read_csv(metrics_csv)

    roc_models = [
        "baseline_cnn",
        "baseline_vit_sup",
        "detector_clean",
        "detector_robust",
        "ablation_random_backbone",
        "ablation_sim_only",
        "ablation_ctx_only",
    ]
    plot_roc_hypothesis_test(
        pred_dir,
        "clean",
        roc_models,
        fig_dir / "roc_hypothesis_test_clean.png",
        "Clean Test ROC Curves (H0: image is real, α = Type I Error)",
    )
    plot_roc_hypothesis_test(
        pred_dir,
        "sdturbo",
        roc_models,
        fig_dir / "roc_hypothesis_test_sdturbo.png",
        "Cross-Generator (SD-Turbo) ROC Curves (H0: image is real)",
    )
    plot_corruption_bars(metrics_df, fig_dir)
    write_markdown_summary(metrics_df, mcnemar_df, results_dir / "results_summary.md")
    print(f"\nStage 7 evaluation complete. Summary saved to {results_dir / 'results_summary.md'}")


if __name__ == "__main__":
    main()
