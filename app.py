"""Stage 8: Gradio demo for mini-spai (v2 native multi-crop + legacy v1 comparison)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import Config, load_config
from spai_mini.fft_utils import (
    filter_image,
    high_pass_mask,
    log_magnitude_spectrum,
    low_pass_mask,
)
from spai_mini.heads import SPAIDetector, build_spai_detector, extract_spectral_features
from spai_mini.inference import aggregate_logits, uncertainty_band, prepare_crops
from spai_mini.ensemble import ImageEnsemble
from spai_mini.preprocess import _ensure_min_side, native_crops, resize_whole, to_tensor64
from spai_mini.utils import load_checkpoint, resolve_device, setup_amp


@dataclass(frozen=True)
class VariantSpec:
    """Configuration, checkpoint, threshold JSON, and mode descriptor for a UI model variant."""

    config_path: Path
    overrides: tuple[str, ...]
    checkpoint_path: Path
    thresholds_path: Path | None
    mode: str  # "v2_native64" or "v1_32px_legacy"
    description: str


VARIANT_SPECS: dict[str, VariantSpec] = {
    "v2_native64": VariantSpec(
        config_path=Path("configs/v2_detector.yaml"),
        overrides=(
            "project.experiment_name=v2_detector_ft",
            "train.partial_finetune=true",
            "train.finetune_blocks=2",
        ),
        checkpoint_path=Path("weights/v2_detector_ft_best.pt"),
        thresholds_path=Path("weights/v2_detector_ft_thresholds.json"),
        mode="v2_native64",
        description="v2 64x64 native texture multi-crop (MFM + last-2 block fine-tuned)",
    ),
    "v2_native64_frozen": VariantSpec(
        config_path=Path("configs/v2_detector.yaml"),
        overrides=(),
        checkpoint_path=Path("weights/v2_detector_best.pt"),
        thresholds_path=Path("weights/v2_detector_thresholds.json"),
        mode="v2_native64",
        description="v2 64x64 native texture multi-crop (frozen MFM backbone + per-patch head)",
    ),
    "v1_32px_legacy": VariantSpec(
        config_path=Path("configs/detector_robust.yaml"),
        overrides=(),
        checkpoint_path=Path("weights/detector_robust_best.pt"),
        thresholds_path=None,
        mode="v1_32px_legacy",
        description="v1 legacy low-res whole-image bicubic detector (CIFAKE-trained, robust)",
    ),
    "v1_32px_clean": VariantSpec(
        config_path=Path("configs/detector_clean.yaml"),
        overrides=(),
        checkpoint_path=Path("weights/detector_clean_best.pt"),
        thresholds_path=None,
        mode="v1_32px_legacy",
        description="v1 legacy low-res whole-image bicubic detector (CIFAKE-trained, clean)",
    ),
}

# Keep the historical variants available for the original course experiments.
VERIFIED = Path("verified")
if (ROOT / VERIFIED / "v2/policy.json").is_file():
    VARIANT_SPECS["v2_verified"] = VariantSpec(
        Path("configs/v2_detector.yaml"), (), VERIFIED / "v2/policy.json",
        VERIFIED / "v2/policy.json", "ensemble", "Two CNNs using RGB and Fourier detail, weighted equally")
if (ROOT / VERIFIED / "v2/spai.json").is_file():
    VARIANT_SPECS["v2_spai_refit"] = VariantSpec(
        Path("configs/v2_detector.yaml"), (), VERIFIED / "v2/spai.pt",
        VERIFIED / "v2/spai.json", "v2_native64", "Refitted mini-SPAI with a frozen real-image encoder")
for alias, name in (("v1_32px_legacy","detector_robust"),("v1_32px_clean","detector_clean")):
    if (ROOT / VERIFIED / "v1" / (name+".json")).is_file():
        VARIANT_SPECS[alias] = VariantSpec(
            Path("configs")/(name+".yaml"),(),VERIFIED/"v1"/(name+".pt"),
            VERIFIED/"v1"/(name+".json"),"v1_32px_legacy","Refitted CIFAKE model for 32×32 images")
DEFAULT_VARIANT = "v2_verified" if "v2_verified" in VARIANT_SPECS else "v2_native64"

VARIANT_ALIASES: dict[str, str] = {
    "detector_robust": "v1_32px_legacy",
    "detector_clean": "v1_32px_clean",
    "v2_detector_ft": "v2_native64",
    "v2_detector": "v2_native64_frozen",
}

MODEL_CACHE: dict[str, tuple[SPAIDetector | ImageEnsemble, Config, dict[str, Any]]] = {}
VAL_REF_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def resolve_variant_key(variant: str) -> str:
    """Resolve primary variant name or legacy alias to a key in `VARIANT_SPECS`."""
    key = VARIANT_ALIASES.get(variant, variant)
    if key not in VARIANT_SPECS:
        raise ValueError(
            f"Unknown detector variant '{variant}'. Choose from {list(VARIANT_SPECS)}"
        )
    return key


def _load_threshold_metadata(spec: VariantSpec, cfg: Config) -> dict[str, Any]:
    """Load threshold JSON if present, falling back to config inference defaults."""
    thr_candidate: Path | None = None
    if spec.thresholds_path is not None:
        thr_candidate = ROOT / spec.thresholds_path
    elif getattr(cfg.infer, "thresholds_file", ""):
        cand = ROOT / cfg.infer.thresholds_file
        if cand.exists():
            thr_candidate = cand

    meta: dict[str, Any] = {
        "recommended_fpr5_threshold": 0.5,
        "val_fpr5_threshold": 0.5,
        "val_best_f1_threshold": 0.5,
        "uncertain_low": float(getattr(cfg.infer, "uncertain_low", 0.3)),
        "uncertain_high": float(getattr(cfg.infer, "uncertain_high", 0.7)),
        "n_crops": int(getattr(cfg.infer, "n_crops", 16)),
        "agg": str(getattr(cfg.infer, "agg", "trimmed_mean")),
        "source_file": None,
    }
    if thr_candidate is not None and thr_candidate.exists():
        loaded = json.loads(thr_candidate.read_text(encoding="utf-8"))
        for k in (
            "decision_threshold",
            "uncertainty_margin",
            "recommended_fpr5_threshold",
            "val_fpr5_threshold",
            "val_best_f1_threshold",
            "uncertain_low",
            "uncertain_high",
            "n_crops",
            "agg",
        ):
            if k in loaded:
                meta[k] = loaded[k]
        meta["source_file"] = str(spec.thresholds_path or cfg.infer.thresholds_file)
    return meta


def get_detector_bundle(
    variant: str = DEFAULT_VARIANT,
) -> tuple[SPAIDetector | ImageEnsemble, Config, dict[str, Any]]:
    """Load and cache `(detector, cfg, threshold_metadata)` for a variant."""
    key = resolve_variant_key(variant)
    if key not in MODEL_CACHE:
        spec = VARIANT_SPECS[key]
        cfg = load_config(ROOT / spec.config_path, overrides=list(spec.overrides))
        device = resolve_device(cfg.project.device)
        if spec.mode == "ensemble":
            detector = ImageEnsemble(ROOT / spec.checkpoint_path.parent,device)
        else:
            detector = build_spai_detector(cfg, load_backbone_weights=False).to(device)
            load_checkpoint(ROOT / spec.checkpoint_path, detector, map_location=device, strict=True)
        detector.eval()
        thr_meta = _load_threshold_metadata(spec, cfg)
        if "decision_threshold" in thr_meta:
            cfg.infer.uncertainty_margin = thr_meta["uncertainty_margin"]
            cfg.infer.n_crops = int(thr_meta["n_crops"])
            cfg.infer.agg = thr_meta["agg"]
        MODEL_CACHE[key] = (detector, cfg, thr_meta)
    return MODEL_CACHE[key]


def get_detector(variant: str = DEFAULT_VARIANT) -> SPAIDetector | ImageEnsemble:
    """Load and cache the selected detector."""
    detector, _, _ = get_detector_bundle(variant)
    return detector


def get_val_similarity_means(sim_mode: str = "per_patch") -> tuple[np.ndarray, np.ndarray] | None:
    """Load mean Real vs Fake similarity vector reference for legacy pooled cache if matching."""
    if sim_mode in VAL_REF_CACHE:
        return VAL_REF_CACHE[sim_mode]
    if sim_mode == "pooled":
        val_pt = ROOT / "data/processed/feature_cache/mfm_tinyvit_r8/val.pt"
        if val_pt.exists():
            d = torch.load(val_pt, map_location="cpu", weights_only=True)
            s = d["s"].numpy()
            y = d["y"].numpy()
            means = (s[y == 0].mean(axis=0), s[y == 1].mean(axis=0))
            VAL_REF_CACHE[sim_mode] = means
            return means
    return None


def detect_low_evidence(rgb: Image.Image) -> list[str]:
    """Check whether an image has low forensic evidence (<128px short side or large flat areas)."""
    warnings_list: list[str] = []
    w, h = rgb.size
    short_side = min(w, h)
    if short_side < 128:
        warnings_list.append(
            f"**Low evidence (small image):** short side is `{short_side} px` (`{w}x{h}` < 128 px); "
            "native patches have limited spatial evidence or required upscaling."
        )

    light = rgb.convert("L")
    if max(w,h)>2400:
        light.thumbnail((2400,2400))
        w,h=light.size
    gray = np.asarray(light, dtype=np.float32) / 255.0
    # Compute exact zero-gradient fraction (solid fills / flat UI regions) and 16x16 block std.
    if h >= 2 and w >= 2:
        dx = np.abs(gray[:, 1:] - gray[:, :-1])
        dy = np.abs(gray[1:, :] - gray[:-1, :])
        grad_flat_frac = float(
            0.5 * (np.mean(dx < 0.002) + np.mean(dy < 0.002))
        )
    else:
        grad_flat_frac = 1.0

    bh, bw = h // 16, w // 16
    if bh >= 1 and bw >= 1:
        blocks = gray[: bh * 16, : bw * 16].reshape(bh, 16, bw, 16)
        block_stds = blocks.std(axis=(1, 3))
        flat_block_frac = float(np.mean(block_stds < 0.015))
    else:
        flat_block_frac = float(gray.std() < 0.015)

    if flat_block_frac >= 0.50 or grad_flat_frac >= 0.45:
        warnings_list.append(
            f"**Low evidence (flat / screenshot-like regions):** `{flat_block_frac * 100:.0f}%` of 16x16 "
            f"blocks have near-zero texture (`std < 0.015`, pixel-flat `{grad_flat_frac * 100:.0f}%`). "
            "Screenshots, graphics, and heavily smoothed images fall outside camera-texture reliability."
        )
    return warnings_list


def classify_three_outcomes(prob_fake: float, uncertain_low: float, uncertain_high: float) -> str:
    """Map probability to the 3-way calibrated outcome: Real / Uncertain / AI-generated."""
    if prob_fake < uncertain_low:
        return "Real"
    if prob_fake <= uncertain_high:
        return "Uncertain"
    return "AI-generated"


def _norm_vis(t: torch.Tensor) -> np.ndarray:
    t_min = t.min()
    t_max = t.max()
    normed = (t - t_min) / (t_max - t_min + 1e-8)
    return normed.permute(1, 2, 0).numpy()


def build_crop_overlay_figure(
    display_img: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    crop_probs: list[float],
    crop_mode: str,
    uncertain_low: float,
    uncertain_high: float,
    cal_threshold: float,
) -> matplotlib.figure.Figure:
    """Plot sampled crop locations overlaid on the image and per-crop fake probabilities."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax_img = axes[0]
    ax_img.imshow(np.asarray(display_img))
    w, h = display_img.size
    ax_img.set_title(f"Evaluated Image ({w}x{h}) — {len(boxes)} {crop_mode} region(s)")
    ax_img.axis("off")

    for i, ((x0, y0, x1, y1), p) in enumerate(zip(boxes, crop_probs), start=1):
        if p < uncertain_low:
            color = "#1b9e77"
        elif p <= uncertain_high:
            color = "#d95f02"
        else:
            color = "#e7298a"
        rect = patches.Rectangle(
            (x0, y0),
            max(1, x1 - x0),
            max(1, y1 - y0),
            linewidth=1.8,
            edgecolor=color,
            facecolor="none",
            alpha=0.9,
        )
        ax_img.add_patch(rect)
        ax_img.text(
            x0 + 2,
            y0 + 10,
            str(i),
            color="white",
            fontsize=7,
            fontweight="bold",
            bbox={"facecolor": color, "alpha": 0.75, "pad": 1.2, "edgecolor": "none"},
        )

    ax_bar = axes[1]
    indices = np.arange(1, len(crop_probs) + 1)
    colors = [
        "#1b9e77" if p < uncertain_low else ("#d95f02" if p <= uncertain_high else "#e7298a")
        for p in crop_probs
    ]
    ax_bar.barh(indices, crop_probs, color=colors, height=0.68, alpha=0.88)
    ax_bar.axvline(uncertain_low, color="#1b9e77", linestyle=":", linewidth=1.2, label=f"Real < {uncertain_low:.4f}")
    ax_bar.axvline(cal_threshold, color="black", linestyle="--", linewidth=1.4, label=f"Threshold {cal_threshold:.4f}")
    ax_bar.axvline(uncertain_high, color="#e7298a", linestyle=":", linewidth=1.2, label=f"AI > {uncertain_high:.4f}")
    ax_bar.set_xlim(0.0, 1.0)
    ax_bar.set_yticks(indices)
    ax_bar.set_yticklabels([f"Crop #{i}" for i in indices], fontsize=8)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Per-crop AI score")
    ax_bar.set_title("Per-crop model scores")
    ax_bar.grid(True, axis="x", alpha=0.25)
    ax_bar.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    return fig


def build_spectrum_figure(
    x_cpu: torch.Tensor,
    x_low: torch.Tensor,
    x_high: torch.Tensor,
    r0: float,
) -> matplotlib.figure.Figure:
    """Create 4-panel figure: analyzed patch, low-pass, high-pass, and centered 2D log-FFT."""
    _, h, w = x_cpu.shape
    cx, cy = w // 2, h // 2
    spec_orig = log_magnitude_spectrum(x_cpu).mean(dim=0).numpy()

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    axes[0].imshow(x_cpu.clamp(0.0, 1.0).permute(1, 2, 0).numpy())
    axes[0].set_title(f"Analyzed Crop ({w}x{h})")
    axes[0].axis("off")

    axes[1].imshow(x_low.clamp(0.0, 1.0).permute(1, 2, 0).numpy())
    axes[1].set_title(f"Low-pass (r <= {r0:g})")
    axes[1].axis("off")

    axes[2].imshow(_norm_vis(x_high))
    axes[2].set_title(f"High-pass (r > {r0:g})")
    axes[2].axis("off")

    im = axes[3].imshow(spec_orig, cmap="viridis")
    circ = plt.Circle((cx, cy), radius=r0, color="crimson", fill=False, linewidth=1.6, linestyle="--")
    axes[3].add_patch(circ)
    axes[3].set_title(f"Centered Log-FFT (r0={r0:g}, Nyquist={h // 2})")
    axes[3].set_xlabel("u")
    axes[3].set_ylabel("v")
    plt.colorbar(im, ax=axes[3], fraction=0.046)

    fig.tight_layout()
    return fig


def build_similarity_figure(
    s_vec: np.ndarray,
    sim_mode: str,
    val_means: tuple[np.ndarray, np.ndarray] | None,
) -> matplotlib.figure.Figure:
    """Plot per-layer cosine similarities across TinyViT blocks 1..6 (`per_patch` or `pooled`)."""
    blocks = np.arange(1, 7)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    titles = ["cos(orig, low)", "cos(orig, high)", "cos(low, high)"]

    if sim_mode == "per_patch" and s_vec.size == 36:
        s_mat = s_vec.reshape(6, 3, 2)  # [pair, (mean, std across spatial patches)]
        for k in range(3):
            ax = axes[k]
            mu = s_mat[:, k, 0]
            sd = s_mat[:, k, 1]
            ax.bar(
                blocks,
                mu,
                yerr=sd,
                capsize=3,
                width=0.55,
                color="steelblue",
                alpha=0.85,
                error_kw={"ecolor": "#333333", "linewidth": 1.1},
                label="Uploaded image (patch mean +/- std)",
            )
            ax.set_title(titles[k])
            ax.set_xlabel("TinyViT Block")
            ax.set_xticks(blocks)
            ax.set_ylim(-0.2, 1.10)
            ax.grid(True, alpha=0.25)
            if k == 0:
                ax.set_ylabel("Per-Patch Cosine Similarity")
                ax.legend(fontsize=7.5)
        fig.suptitle("Per-Layer Per-Patch Spectral Similarity (36-dim: Mean +/- Patch Std)", fontsize=11)
    else:
        s_mat = s_vec.reshape(6, 3)
        for k in range(3):
            ax = axes[k]
            ax.bar(blocks, s_mat[:, k], width=0.55, color="steelblue", alpha=0.85, label="Uploaded image")
            if val_means is not None:
                real_m = val_means[0].reshape(6, 3)[:, k]
                fake_m = val_means[1].reshape(6, 3)[:, k]
                ax.plot(blocks, real_m, "g--o", linewidth=1.5, markersize=4, label="Val Real mean")
                ax.plot(blocks, fake_m, "r:s", linewidth=1.5, markersize=4, label="Val Fake mean")
            ax.set_title(titles[k])
            ax.set_xlabel("TinyViT Block")
            ax.set_xticks(blocks)
            ax.set_ylim(-0.1, 1.05)
            ax.grid(True, alpha=0.25)
            if k == 0:
                ax.set_ylabel("Cosine Similarity")
                ax.legend(fontsize=7.5)
        fig.suptitle("Per-Layer Pooled Spectral Reconstruction Similarity (18-dim)", fontsize=11)

    fig.tight_layout()
    return fig


def _extract_ui_crops(
    rgb: Image.Image,
    cfg: Config,
    thr_meta: dict[str, Any],
    seed: int,
) -> tuple[Image.Image, list[Image.Image], list[tuple[int, int, int, int]], str]:
    """Prepare inference crop(s) and overlay coordinates without any re-encoding."""
    crops, boxes = prepare_crops(rgb, cfg, seed)
    display = _ensure_min_side(rgb, size=cfg.data.image_size)[0] if cfg.data.crop_mode == "native" else rgb
    return display, crops, boxes, cfg.data.crop_mode


def member_figure(detector, member_logits):
    scores = member_logits.sigmoid().cpu().numpy()
    labels = [f"{n.removesuffix('.pt').replace('_',' ')} ({w:.0%} weight)" for n,w in zip(detector.names,detector.policy["weights"])]
    fig, ax = plt.subplots(figsize=(9,2.8))
    bars = ax.barh(labels, scores, color=["#24776c" if "spectral" in n else "#355578" for n in labels])
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_xlim(0,1.1)
    ax.set_title("Individual AI scores before combining models")
    fig.tight_layout()
    return fig


@torch.no_grad()
def analyze_image(
    image: Image.Image | None,
    variant: str = DEFAULT_VARIANT,
    r0: float | None = None,
    threshold: float | None = None,
) -> tuple[
    dict[str, float],
    str,
    matplotlib.figure.Figure | None,
    matplotlib.figure.Figure | None,
    matplotlib.figure.Figure | None,
]:
    """Run mini-spai analysis (v2 native multi-crop or v1 legacy resize) on a PIL image."""
    if image is None:
        return {}, "Please upload an image to analyze.", None, None, None

    resolved_key = resolve_variant_key(variant)
    spec = VARIANT_SPECS[resolved_key]
    detector, cfg, thr_meta = get_detector_bundle(resolved_key)
    device = next(detector.parameters()).device
    amp_ctx_factory, _ = setup_amp(device, cfg.project.amp_dtype)

    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    size = int(cfg.data.image_size)
    nyquist = float(size // 2)

    r0_default = float(cfg.model.r0)
    if r0 is None:
        r0_val = r0_default
        r0_note = f"`{r0_val:g}` (config default)"
    else:
        raw_r0 = float(r0)
        r0_val = max(1.0, min(raw_r0, nyquist - 0.5))
        if abs(r0_val - raw_r0) > 1e-6:
            r0_note = f"`{r0_val:g}` (clamped from `{raw_r0:g}` for {size}x{size}, Nyquist={nyquist:g})"
        else:
            r0_note = f"`{r0_val:g}`"

    default_cal_thr = decision_default(thr_meta)
    cal_thr = default_cal_thr if threshold is None or cfg.data.crop_mode=="resize" or abs(float(threshold)-default_cal_thr)<0.00005 else float(threshold)
    if cfg.infer.uncertainty_margin is not None:
        # Old checkpoints store fixed bounds that predate the slider-relative band.
        u_low, u_high = uncertainty_band(cfg, cal_thr)
    else:
        u_low, u_high = float(thr_meta["uncertain_low"]), float(thr_meta["uncertain_high"])
    agg_mode = str(thr_meta.get("agg", getattr(cfg.infer, "agg", "trimmed_mean")))
    sim_mode = str(getattr(cfg.model, "sim_mode", "pooled"))

    display_img, crops_pil, boxes, crop_mode = _extract_ui_crops(
        rgb, cfg, thr_meta, seed=int(cfg.project.seed)
    )
    batch_cpu = torch.stack([to_tensor64(c, size=size) for c in crops_pil], dim=0)
    batch_dev = batch_cpu.to(device)

    ensemble = isinstance(detector, ImageEnsemble)
    with amp_ctx_factory():
        if ensemble:
            agg_logit, crop_logits, member_logits = detector.image_scores(batch_dev)
        else:
            s, f_last = extract_spectral_features(
                detector.backbone, batch_dev, r0=r0_val, no_grad=True, sim_mode=sim_mode
            )
            crop_logits = detector.head(s, f_last).float().reshape(-1)
            agg_logit = aggregate_logits(crop_logits, mode=agg_mode)
    prob_fake = float(torch.sigmoid(agg_logit).item())
    prob_real = 1.0 - prob_fake
    crop_probs = torch.sigmoid(crop_logits).cpu().numpy().tolist()
    s_mean_np = None if ensemble else s.float().mean(dim=0).cpu().numpy()

    # Decompose the top-textured crop for the 2D spectrum visualization
    x_vis = batch_cpu[0]
    m_low = low_pass_mask(size, size, r=r0_val)
    m_high = high_pass_mask(size, size, r=r0_val)
    x_low = filter_image(x_vis, m_low)
    x_high = filter_image(x_vis, m_high)

    fig_spec = build_spectrum_figure(x_vis, x_low, x_high, r0_val)
    fig_sim = member_figure(detector, member_logits) if ensemble else build_similarity_figure(s_mean_np, sim_mode, get_val_similarity_means(sim_mode))
    fig_crops = build_crop_overlay_figure(
        display_img, boxes, crop_probs, crop_mode, u_low, u_high, cal_thr
    )

    outcome = classify_three_outcomes(prob_fake, u_low, u_high)
    warnings_list = detect_low_evidence(rgb)
    if cfg.data.crop_mode=="native" and (len(boxes)<4 or any("flat /" in w for w in warnings_list)):
        outcome = "Insufficient detail"
    if ensemble:
        r0_note += " (illustration only)"
    elif r0_val != r0_default:
        warnings_list.append("Experimental cutoff. The default threshold was fitted at a different radius.")
    if abs(cal_thr-default_cal_thr)>0.00005:
        warnings_list.append("Manual threshold. The published results use the model default.")
    if "decision_threshold" not in thr_meta:
        warnings_list.append("Historical model for comparison. Uses the original decision settings.")

    crop_lines = [
        f"| `#{i}` | `({b[0]}, {b[1]})->({b[2]}, {b[3]})` | `{p:.4f}` | `{lg:+.3f}` |"
        for i, (b, p, lg) in enumerate(
            zip(boxes, crop_probs, crop_logits.cpu().numpy().tolist()), start=1
        )
    ]
    crop_table = "\n".join(
        ["| Crop | Box `(x0,y0)->(x1,y1)` | AI score | Logit |", "| --- | --- | --- | --- |"]
        + crop_lines
    )

    thr_src = thr_meta["source_file"] or "default (`0.50` / no JSON)"
    warn_block = "\n\n> " + "\n> ".join(warnings_list) if warnings_list else ""
    scale_note = (
        f"native `{size}x{size}` texture crops (`{len(crops_pil)}` crops, `{agg_mode}` logit agg)"
        if crop_mode == "native"
        else f"center square resized to `{size}x{size}` bicubic (legacy 1-crop)"
    )

    summary = (
        f"### Outcome: **{outcome}** *(3-way band: Real `< {u_low:.4f}`, "
        f"Uncertain `{u_low:.4f}–{u_high:.4f}`, AI-generated `> {u_high:.4f}`)*\n"
        f"- **Decision threshold** `{cal_thr:.4f}` (model default `{default_cal_thr:.4f}`)\n"
        f"- **AI score**: `{prob_fake:.4f}` | **Real score**: `{prob_real:.4f}` "
        f"(logit `{float(agg_logit.item()):+.4f}`)\n"
        f"- **Variant**: `{resolved_key}` — {spec.description}\n"
        f"- **Input image**: `{orig_w}x{orig_h}` RGB -> {scale_note}; **no re-encode applied**\n"
        f"- **Frequency cutoff r0**: {r0_note} | **Thresholds source**: `{thr_src}`"
        f"{warn_block}\n\n"
        f"<details><summary>Per-Crop Scores ({len(crops_pil)} crops)</summary>\n\n{crop_table}\n\n</details>"
    )
    label_dict = {"Fake (AI-Generated)": prob_fake, "Real": prob_real}
    for figure in (fig_spec, fig_sim, fig_crops):
        plt.close(figure)
    return label_dict, summary, fig_spec, fig_sim, fig_crops


def decision_default(meta):
    return float(meta.get("decision_threshold", meta.get("recommended_fpr5_threshold",0.5)))


def _variant_slider_defaults(variant: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return UI defaults `(r0_update, threshold_val)` when switching variant."""
    import gradio as gr

    key = resolve_variant_key(variant)
    _, cfg, thr_meta = get_detector_bundle(key)
    size = int(cfg.data.image_size)
    max_r = max(4, size // 2 - 2)
    min_r = max(2, size // 8)
    r0_update = gr.update(minimum=min_r, maximum=max_r, step=1, value=float(cfg.model.r0), interactive=key!="v2_verified")
    return r0_update, gr.update(value=round(decision_default(thr_meta),4), interactive=cfg.data.crop_mode=="native")


def create_demo():
    """Keep uploads, verdicts and inference callbacks separate for each source."""
    import gradio as gr
    from spai_mini.media_ui import (HEADER, INTRO, FOOT, clip_result, idle,
                                    photo_result)
    # Build the interface even in a source-only checkout. Load trusted weights on demand.
    if "v2_verified" in VARIANT_SPECS:
        detector, default_cfg, default_thr = get_detector_bundle("v2_verified")
    else:
        detector = None
        default_cfg = load_config(ROOT / "configs/v2_detector.yaml")
        default_thr = {"decision_threshold": 0.5}
    cutoff = round(decision_default(default_thr), 4)

    def check_youtube(image):
        if detector is None:
            raise gr.Error("Model files are missing. See the README for local setup and restart the app.")
        return photo_result(detector, image, True)

    def check_image(image):
        if detector is None:
            raise gr.Error("Model files are missing. See the README for local setup and restart the app.")
        return photo_result(detector, image, False)

    def check_video(video):
        if detector is None:
            raise gr.Error("Model files are missing. See the README for local setup and restart the app.")
        return clip_result(detector, video)

    def compare(image, variant, radius, threshold):
        if detector is None:
            raise gr.Error("Model files are missing. See the README for local setup and restart the app.")
        _, details, spectrum, models, crops = analyze_image(image, variant, radius, threshold)
        return details, crops, spectrum, models

    def ready():
        return idle()

    def checker(title, hint, action, handler, api_name, *, clip=False):
        with gr.Row(elem_classes="mr-grid"):
            with gr.Column(scale=10, min_width=280, elem_classes="mr-input"):
                gr.HTML(f'<div class="mr-guide"><h2>{title}</h2><p>{hint}</p></div>',
                        apply_default_css=False)
                common = dict(show_label=False, label=title, height=242,
                              buttons=[], elem_classes="mr-upload")
                if clip:
                    item = gr.Video(sources=["upload"], **common)
                else:
                    item = gr.Image(type="pil", format="png", sources=["upload","clipboard"], **common)
                submit = gr.Button(action, variant="primary", elem_classes="mr-action")
            with gr.Column(scale=11, min_width=280):
                output = gr.HTML(idle(), elem_classes="mr-result", apply_default_css=False)
        submit.click(handler, item, output, api_name=api_name,
                     concurrency_id="inference", show_progress="minimal")
        item.change(ready, outputs=output, queue=False, show_progress="hidden",
                    api_visibility="private")
        return item

    with gr.Blocks(title="mini-SPAI | Media checker", fill_width=True, analytics_enabled=False) as demo:
        if detector is None:
            gr.Markdown("**Source preview** · Predictions require local model files. See the README and restart after setup.")
        gr.HTML(HEADER, apply_default_css=False)
        gr.HTML(INTRO, apply_default_css=False)
        with gr.Tabs(elem_id="mr-sources"):
            with gr.Tab("YouTube frames", id="youtube"):
                checker("Screenshot from a video",
                        "Paste or upload a frame. Crop out browser tabs, subtitles and playback controls.",
                        "Analyze frame", check_youtube, "check_youtube")
                with gr.Accordion("Check several frames from a video clip", open=False, elem_id="mr-clip"):
                    checker("Short video clip",
                            "Upload a local video to check frames, texture and motion. MP4 works best.",
                            "Analyze clip", check_video, "check_video", clip=True)
            with gr.Tab("Regular images", id="photo"):
                image = checker("Photo or standalone image",
                                "Use the original photo or generated image. JPG and PNG work best.",
                                "Analyze image", check_image, "check_image")
                with gr.Accordion("Research tools · earlier image models", open=False, elem_id="mr-lab"):
                    gr.Markdown("Compare older models on the regular image above. Their raw scores can differ from the main verdict.")
                    with gr.Row():
                        variant = gr.Dropdown(choices=[DEFAULT_VARIANT]+[k for k in VARIANT_SPECS if k!=DEFAULT_VARIANT],
                                              value=DEFAULT_VARIANT,label="Comparison model",filterable=False)
                        radius = gr.Slider(minimum=2,maximum=default_cfg.data.image_size//2-2,
                                           value=default_cfg.model.r0,step=1,interactive=DEFAULT_VARIANT!="v2_verified",
                                           label="Frequency radius")
                        threshold = gr.Slider(minimum=.05,maximum=.95,step=.0001,value=cutoff,label="Comparison threshold")
                    compare_button = gr.Button("Run image comparison")
                    details = gr.Markdown()
                    with gr.Row():
                        plots = [gr.Plot(label=name) for name in ("Regions","Spectrum","Model details")]
        gr.HTML(FOOT, apply_default_css=False)
        compare_button.click(compare,[image,variant,radius,threshold],[details,*plots],
                             api_name="compare",concurrency_id="inference")
        variant.change(_variant_slider_defaults,variant,[radius,threshold],show_progress="hidden")
        for control in [image, variant, radius, threshold]:
            control.change(lambda: ("",None,None,None), outputs=[details,*plots],
                           queue=False,show_progress="hidden",api_visibility="private")
    return demo



def main() -> None:
    import gradio as gr
    from spai_mini.media_ui import CSS
    parser = argparse.ArgumentParser(description="Launch the mini-SPAI media checker.")
    parser.add_argument("--server-name", type=str, default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    demo = create_demo()
    theme = gr.themes.Base(primary_hue="teal",neutral_hue="slate",
                           font=["Segoe UI","Arial","sans-serif"],font_mono=["Consolas","monospace"])
    demo.launch(server_name=args.server_name,server_port=args.server_port,share=args.share,
                inbrowser=not args.no_browser,theme=theme,css=CSS,footer_links=[])


if __name__ == "__main__":
    main()
