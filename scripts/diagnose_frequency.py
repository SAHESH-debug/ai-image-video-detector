"""Frequency & sharpness shortcut diagnostic: compares old 32px vs new 64px native detectors."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import Config, load_config, seed_everything
from spai_mini.fft_utils import filter_image, high_pass_mask, low_pass_mask
from spai_mini.heads import build_spai_detector, extract_spectral_features
from spai_mini.inference import aggregate_logits_batch
from spai_mini.preprocess import native_crops, resize_whole
from spai_mini.utils import load_checkpoint, resolve_device

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def similarity_feature_names(num_layers: int = 6, sim_mode: str = "pooled") -> list[str]:
    """Return human-readable names for pooled (18) or per_patch (36) similarity entries."""
    names: list[str] = []
    for layer in range(1, num_layers + 1):
        if sim_mode == "per_patch":
            for pair in ("(orig,low)", "(orig,high)", "(low,high)"):
                names.append(f"L{layer}_mean{pair}")
                names.append(f"L{layer}_std{pair}")
        else:
            names.extend(
                [
                    f"L{layer}_cos(orig,low)",
                    f"L{layer}_cos(orig,high)",
                    f"L{layer}_cos(low,high)",
                ]
            )
    return names


def load_center_resized_tensor(path: Path, size: int = 32) -> torch.Tensor:
    """Load image as RGB, center-crop to square if needed, bicubic-resize to size x size in [0, 1]."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w != h:
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            rgb = rgb.crop((left, top, left + side, top + side))
        if rgb.size != (size, size):
            rgb = rgb.resize((size, size), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def collect_cifake_test_reals(csv_path: Path, max_images: int = 200, seed: int = 42) -> list[Path]:
    """Sample up to `max_images` real (label=0) images from CIFAKE test.csv."""
    if not csv_path.exists():
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reals = [ROOT / r["path"] for r in csv.DictReader(f) if int(r["label"]) == 0]
    reals = [p for p in reals if p.exists()]
    if len(reals) > max_images:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(reals), size=max_images, replace=False).tolist())
        reals = [reals[i] for i in idx]
    return reals


def collect_csv_label_paths(csv_path: Path, label: int, max_images: int = 200, seed: int = 42) -> list[Path]:
    """Sample up to `max_images` paths with given `label` from a dataset CSV."""
    if not csv_path.exists():
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = [ROOT / r["path"] for r in csv.DictReader(f) if int(r["label"]) == int(label)]
    rows = [p for p in rows if p.exists()]
    if len(rows) > max_images:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(rows), size=max_images, replace=False).tolist())
        rows = [rows[i] for i in idx]
    return rows


def collect_folder_images(folder: Path, max_images: int = 200, seed: int = 42) -> list[Path]:
    """Recursively collect up to `max_images` image paths from `folder`."""
    if not folder.exists():
        return []
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if len(paths) > max_images:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(paths), size=max_images, replace=False).tolist())
        paths = [paths[i] for i in idx]
    return paths


def compute_laplacian_variance(x_crops: torch.Tensor) -> np.ndarray:
    """Compute per-image mean 4-neighbor discrete Laplacian variance over `(N, K, 3, H, W)` tensor."""
    if x_crops.ndim == 4:
        x_crops = x_crops.unsqueeze(1)
    gray = (
        0.299 * x_crops[:, :, 0]
        + 0.587 * x_crops[:, :, 1]
        + 0.114 * x_crops[:, :, 2]
    ).float()
    lap = (
        gray[..., :-2, 1:-1]
        + gray[..., 2:, 1:-1]
        + gray[..., 1:-1, :-2]
        + gray[..., 1:-1, 2:]
        - 4.0 * gray[..., 1:-1, 1:-1]
    )
    crop_vars = lap.var(dim=(-2, -1), unbiased=False)
    return crop_vars.mean(dim=1).cpu().numpy()


def _linear_slope_and_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Hand-coded OLS slope and Pearson correlation without scipy.stats."""
    if len(x) < 3:
        return float("nan"), float("nan")
    dx = x - float(np.mean(x))
    dy = y - float(np.mean(y))
    denom_x = float(np.sum(dx * dx))
    denom_y = float(np.sum(dy * dy))
    if denom_x <= 1e-12 or denom_y <= 1e-12:
        return 0.0, 0.0
    cov = float(np.sum(dx * dy))
    return cov / denom_x, cov / float(np.sqrt(denom_x * denom_y))


def load_model_crops_tensor(
    paths: list[Path],
    size: int,
    crop_mode: str,
    n_crops: int,
    seed: int = 42,
) -> torch.Tensor:
    """Prepare `(N, K, 3, size, size)` float32 tensor in [0, 1] matching config's crop mode."""
    items: list[torch.Tensor] = []
    for idx, p in enumerate(paths):
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            rng = random.Random(seed)
            if crop_mode == "resize":
                resized = resize_whole(rgb, size=size, rng=rng, train=False)
                arr = np.asarray(resized, dtype=np.float32) / 255.0
                t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
            else:
                crops = native_crops(rgb, n=n_crops, size=size, rng=rng, mode="texture")
                t = torch.stack(
                    [
                        torch.from_numpy(np.asarray(c, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
                        for c in crops
                    ],
                    dim=0,
                )
            items.append(t)
    return torch.stack(items, dim=0)


@torch.no_grad()
def evaluate_frequency_conditions(
    detector: torch.nn.Module,
    x_cpu: torch.Tensor,
    r0_detector: float,
    device: torch.device,
    agg_mode: str = "trimmed_mean",
    sim_mode: str = "pooled",
) -> dict[str, dict[str, np.ndarray]]:
    """Run (a) unperturbed, (b) low-pass r in {0.9,0.6,0.4}*Nyquist, (c) high-pass r in {0.4,0.6}*Nyquist."""
    detector.eval()
    if x_cpu.ndim == 4:
        x_in = x_cpu.unsqueeze(1)
    else:
        x_in = x_cpu
    n_img, k_crops, c_ch, h, w = x_in.shape
    nyquist = min(h, w) / 2.0

    cond_masks: list[tuple[str, torch.Tensor | None]] = [("orig", None)]
    for frac in (0.9, 0.6, 0.4):
        cond_masks.append((f"low_{frac:.1f}N", low_pass_mask(h, w, r=frac * nyquist, device=device, dtype=torch.float32)))
    for frac in (0.4, 0.6):
        cond_masks.append((f"high_{frac:.1f}N", high_pass_mask(h, w, r=frac * nyquist, device=device, dtype=torch.float32)))

    results: dict[str, dict[str, np.ndarray]] = {}
    img_bs = max(4, 128 // max(1, k_crops))
    for cond_name, mask in cond_masks:
        probs_list: list[np.ndarray] = []
        s_list: list[np.ndarray] = []
        for start in range(0, n_img, img_bs):
            sub = x_in[start : start + img_bs]
            b = sub.shape[0]
            flat = sub.reshape(b * k_crops, c_ch, h, w).to(device)
            if mask is not None:
                flat = filter_image(flat, mask)
            s_flat, f_last = extract_spectral_features(
                detector.backbone,  # type: ignore[attr-defined]
                flat,
                r0=r0_detector,
                no_grad=True,
                sim_mode=sim_mode,
            )
            crop_logits = detector.head(s_flat, f_last).float().reshape(b, k_crops)  # type: ignore[attr-defined]
            img_logits = aggregate_logits_batch(crop_logits, mode=agg_mode)
            probs_list.append(torch.sigmoid(img_logits).cpu().numpy())
            s_img = s_flat.float().reshape(b, k_crops, -1).mean(dim=1)
            s_list.append(s_img.cpu().numpy())
        results[cond_name] = {
            "probs": np.concatenate(probs_list, axis=0),
            "s": np.concatenate(s_list, axis=0),
        }
    return results


def plot_group_histograms(
    group_results: dict[str, dict[str, dict[str, np.ndarray]]],
    out_path: Path,
    model_name: str,
) -> None:
    """Plot fake-probability distributions across image groups and frequency conditions."""
    present_groups = [g for g, res in group_results.items() if res]
    if not present_groups:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    colors = {
        "cifake_real": "tab:blue",
        "v2_test_real": "tab:cyan",
        "v2_test_fake": "tab:red",
        "mine_real": "tab:green",
        "youtube_real": "tab:orange",
        "ai_other": "tab:purple",
    }
    bins = np.linspace(0.0, 1.0, 26)

    for g in present_groups:
        probs = group_results[g]["orig"]["probs"]
        if len(probs) >= 3:
            axes[0].hist(
                probs,
                bins=bins,
                alpha=0.45,
                density=True,
                color=colors.get(g, "tab:gray"),
                label=f"{g} (n={len(probs)}, mean={probs.mean():.3f})",
            )
        else:
            for p_val in probs:
                axes[0].axvline(
                    float(p_val),
                    color=colors.get(g, "tab:gray"),
                    linestyle="-",
                    linewidth=2.0,
                    label=f"{g} (n={len(probs)}, mean={probs.mean():.3f})",
                )
    axes[0].axvline(0.5, color="crimson", linestyle="--", linewidth=1.2, label="Threshold 0.5")
    axes[0].set_title(f"{model_name}: Original P(Fake) Distribution")
    axes[0].set_xlabel("Predicted P(Fake)")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    conds = ["orig", "low_0.9N", "low_0.6N", "low_0.4N", "high_0.4N", "high_0.6N"]
    x_pos = np.arange(len(conds))
    for g in present_groups:
        means = [float(group_results[g][c]["probs"].mean()) for c in conds]
        axes[1].plot(x_pos, means, marker="o", linewidth=2, color=colors.get(g, "tab:gray"), label=g)
    axes[1].axhline(0.5, color="crimson", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(conds, rotation=20, ha="right")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].set_ylabel("Mean P(Fake)")
    axes[1].set_title(f"{model_name}: Sensitivity to High/Low Frequency Removal")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_sharpness_slopes(
    score_rows: list[dict[str, Any]],
    out_path: Path,
    models_order: list[str],
) -> None:
    """Plot P(Fake) vs log10(Laplacian variance) per model across groups (Section 3.12)."""
    present = [m for m in models_order if any(r["model"] == m for r in score_rows)]
    if not present:
        return
    cols = min(2, len(present))
    rows_n = int(np.ceil(len(present) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(6.5 * cols, 4.6 * rows_n), squeeze=False)
    colors = {
        "cifake_real": "tab:blue",
        "v2_test_real": "tab:cyan",
        "v2_test_fake": "tab:red",
        "mine_real": "tab:green",
        "youtube_real": "tab:orange",
        "ai_other": "tab:purple",
    }

    for idx, m_name in enumerate(present):
        ax = axes[idx // cols, idx % cols]
        m_rows = [r for r in score_rows if r["model"] == m_name]
        real_x, real_y = [], []
        by_group: dict[str, list[dict[str, Any]]] = {}
        for r in m_rows:
            by_group.setdefault(str(r["group"]), []).append(r)
            if r["group"] in ("cifake_real", "v2_test_real", "mine_real", "youtube_real"):
                real_x.append(np.log10(float(r["lap_var"]) + 1e-8))
                real_y.append(float(r["p_orig"]))
        for gname, g_list in by_group.items():
            xs = np.array([np.log10(float(r["lap_var"]) + 1e-8) for r in g_list])
            ys = np.array([float(r["p_orig"]) for r in g_list])
            ax.scatter(xs, ys, s=14, alpha=0.5, color=colors.get(gname, "tab:gray"), label=gname)
        if len(real_x) >= 3:
            rx = np.asarray(real_x)
            ry = np.asarray(real_y)
            slope, corr = _linear_slope_and_corr(rx, ry)
            grid = np.linspace(float(rx.min()), float(rx.max()), 50)
            intercept = float(np.mean(ry) - slope * np.mean(rx))
            ax.plot(grid, slope * grid + intercept, color="black", linewidth=2.0, linestyle="--", label=f"real fit (slope={slope:.3f}, r={corr:.3f})")
        ax.set_title(f"{m_name}: P(Fake) vs log10(Laplacian Var)")
        ax.set_xlabel("log10(Discrete Laplacian Variance)")
        ax.set_ylabel("Predicted P(Fake)")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5)

    for j in range(len(present), rows_n * cols):
        axes[j // cols, j % cols].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose frequency & sharpness bias across old vs new detectors.")
    parser.add_argument("--max-images", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("both", "legacy", "v2"), default="both")
    parser.add_argument("--mine-dir", type=Path, default=Path("data/realworld/mine_real"))
    parser.add_argument("--youtube-dir", type=Path, default=Path("data/realworld/youtube_real"))
    parser.add_argument("--ai-other-dir", type=Path, default=Path("data/realworld/ai_other"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/csv/test.csv"))
    parser.add_argument("--v2-test-csv", type=Path, default=Path("data/csv/v2_test.csv"))
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device("cuda")

    mine_folder = ROOT / args.mine_dir
    if not mine_folder.exists() or not collect_folder_images(mine_folder, max_images=1):
        alt_mine = ROOT / "data/realworld/mine"
        if alt_mine.exists():
            mine_folder = alt_mine

    yt_folder = ROOT / args.youtube_dir
    if not yt_folder.exists() or not collect_folder_images(yt_folder, max_images=1):
        alt_yt = ROOT / "data/realworld/youtube"
        if alt_yt.exists():
            yt_folder = alt_yt

    groups_paths = {
        "cifake_real": collect_csv_label_paths(ROOT / args.test_csv, label=0, max_images=args.max_images, seed=args.seed),
        "v2_test_real": collect_csv_label_paths(ROOT / args.v2_test_csv, label=0, max_images=args.max_images, seed=args.seed),
        "v2_test_fake": collect_csv_label_paths(ROOT / args.v2_test_csv, label=1, max_images=args.max_images, seed=args.seed),
        "mine_real": collect_folder_images(mine_folder, max_images=args.max_images, seed=args.seed),
        "youtube_real": collect_folder_images(yt_folder, max_images=args.max_images, seed=args.seed),
        "ai_other": collect_folder_images(ROOT / args.ai_other_dir, max_images=args.max_images, seed=args.seed),
    }

    for gname, paths in groups_paths.items():
        print(f"[GROUP] {gname:14s}: {len(paths)} images", flush=True)

    if all(not v for v in groups_paths.values()):
        raise FileNotFoundError("No images found in any diagnostic group.")

    variants: list[tuple[str, str, list[str], str]] = []
    if args.mode in ("both", "legacy"):
        variants.extend(
            [
                ("detector_clean", "configs/detector_clean.yaml", ["data.crop_mode=resize"], "weights/detector_clean_best.pt"),
                ("detector_robust", "configs/detector_robust.yaml", ["data.crop_mode=resize"], "weights/detector_robust_best.pt"),
            ]
        )
    if args.mode in ("both", "v2"):
        variants.extend(
            [
                (
                    "v2_detector_ft",
                    "configs/v2_detector.yaml",
                    ["project.experiment_name=v2_detector_ft", "train.partial_finetune=true", "train.finetune_blocks=2"],
                    "weights/v2_detector_ft_best.pt",
                ),
                ("v2_detector", "configs/v2_detector.yaml", [], "weights/v2_detector_best.pt"),
                (
                    "v2_detector_no_bandlimit",
                    "configs/v2_detector.yaml",
                    ["project.experiment_name=v2_detector_no_bandlimit", "aug.bandlimit_p=0.0"],
                    "weights/v2_detector_no_bandlimit_best.pt",
                ),
            ]
        )

    tensor_cache: dict[tuple[int, str, int], dict[str, torch.Tensor | None]] = {}
    score_rows: list[dict[str, Any]] = []
    report_lines = ["# Frequency & Sharpness Bias Diagnostic Report (Old 32px vs New 64px)", ""]
    gate2_summary: list[dict[str, Any]] = []

    for var_name, cfg_rel, overrides, ckpt_rel in variants:
        ckpt_path = ROOT / ckpt_rel
        if not ckpt_path.exists():
            print(f"[SKIP] Missing checkpoint {ckpt_path}")
            continue

        cfg = load_config(ROOT / cfg_rel, overrides=overrides)
        img_size = int(cfg.data.image_size)
        crop_mode = "resize" if img_size <= 32 else str(getattr(cfg.data, "crop_mode", "resize"))
        n_crops = int(getattr(cfg.infer, "n_crops", 16)) if crop_mode == "native" else 1
        agg_mode = str(getattr(cfg.infer, "agg", "trimmed_mean"))
        sim_mode = str(getattr(cfg.model, "sim_mode", "pooled"))
        nyquist = img_size / 2.0

        cache_key = (img_size, crop_mode, n_crops)
        if cache_key not in tensor_cache:
            tensor_cache[cache_key] = {
                gname: (
                    load_model_crops_tensor(paths, size=img_size, crop_mode=crop_mode, n_crops=n_crops, seed=args.seed)
                    if paths
                    else None
                )
                for gname, paths in groups_paths.items()
            }
        group_tensors = tensor_cache[cache_key]

        det = build_spai_detector(cfg, load_backbone_weights=False).to(device)
        load_checkpoint(ckpt_path, det, map_location=device, strict=True)
        sim_names = similarity_feature_names(cfg.model.depth, sim_mode=sim_mode)

        var_results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        print(
            f"\n=== Model: {var_name} (size={img_size}, crop={crop_mode}, K={n_crops}, r0={cfg.model.r0}, Nyquist={nyquist:g}) ===",
            flush=True,
        )
        report_lines.extend(
            [
                f"## Model: `{var_name}` (`size={img_size}`, `crop={crop_mode}`, `K={n_crops}`, `r0={cfg.model.r0}`, `Nyquist={nyquist:g}`)",
                "",
            ]
        )

        for gname, x_cpu in group_tensors.items():
            if x_cpu is None:
                var_results[gname] = {}
                report_lines.append(f"- `{gname}`: **MISSING** (0 images)")
                continue

            res = evaluate_frequency_conditions(
                det,
                x_cpu,
                r0_detector=cfg.model.r0,
                device=device,
                agg_mode=agg_mode,
                sim_mode=sim_mode,
            )
            var_results[gname] = res
            s_orig = res["orig"]["s"]
            lap_vars = compute_laplacian_variance(x_cpu)
            log_lap = np.log10(lap_vars + 1e-8)
            slope, corr = _linear_slope_and_corr(log_lap, res["orig"]["probs"])

            delta_low06 = abs(float(res["orig"]["probs"].mean()) - float(res["low_0.6N"]["probs"].mean()))
            if gname in ("v2_test_real", "youtube_real", "cifake_real"):
                gate2_summary.append(
                    {
                        "model": var_name,
                        "group": gname,
                        "n": len(paths := groups_paths[gname]),
                        "p_orig": float(res["orig"]["probs"].mean()),
                        "p_low_0.6N": float(res["low_0.6N"]["probs"].mean()),
                        "abs_delta": delta_low06,
                        "sharpness_slope": slope,
                        "sharpness_corr": corr,
                    }
                )

            for i, img_p in enumerate(groups_paths[gname]):
                score_rows.append(
                    {
                        "model": var_name,
                        "group": gname,
                        "path": str(img_p.relative_to(ROOT)),
                        "lap_var": float(lap_vars[i]),
                        "p_orig": float(res["orig"]["probs"][i]),
                        "p_low_0.9N": float(res["low_0.9N"]["probs"][i]),
                        "p_low_0.6N": float(res["low_0.6N"]["probs"][i]),
                        "p_low_0.4N": float(res["low_0.4N"]["probs"][i]),
                        "p_high_0.4N": float(res["high_0.4N"]["probs"][i]),
                        "p_high_0.6N": float(res["high_0.6N"]["probs"][i]),
                    }
                )

            print(
                f"\n  Group: {gname} (n={x_cpu.shape[0]}) | |Δ(orig-low0.6N)|={delta_low06:.4f} | "
                f"sharp_slope={slope:.4f} (r={corr:.3f})"
            )
            report_lines.extend(
                [
                    f"### Group `{gname}` (n = {x_cpu.shape[0]} | |Δ(orig - low_0.6N)| = **{delta_low06:.4f}** | sharpness slope = `{slope:.4f}`, r = `{corr:.3f}`)",
                    "",
                    "| Condition | Mean P(Fake) | Std P(Fake) | Pred Fake Rate (>=0.5) | Top-3 Changed Similarity Dims |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for cond_name, data in res.items():
                probs = data["probs"]
                mean_p = float(probs.mean())
                std_p = float(probs.std())
                fake_rate = float((probs >= 0.5).mean())
                if cond_name == "orig":
                    top_str = "—"
                else:
                    delta_s = np.abs(data["s"] - s_orig).mean(axis=0)
                    top_idx = np.argsort(delta_s)[::-1][:3]
                    top_str = ", ".join(f"{sim_names[i]} ({delta_s[i]:.3f})" for i in top_idx)
                print(
                    f"    {cond_name:10s} | mean_p={mean_p:.4f} (std={std_p:.4f}) | "
                    f"pred_fake={fake_rate*100:5.1f}% | top_s_shift: {top_str}"
                )
                report_lines.append(
                    f"| `{cond_name}` | {mean_p:.4f} | {std_p:.4f} | {fake_rate*100:.1f}% | {top_str} |"
                )
            report_lines.append("")

        fig_out = ROOT / "results" / "figures" / f"diagnose_frequency_{var_name}.png"
        plot_group_histograms(var_results, fig_out, var_name)
        print(f"Saved histogram & curve figure -> {fig_out}")

    if gate2_summary:
        report_lines.extend(
            [
                "## Summary: Frequency Sensitivity (Gate 2) & Sharpness Slope",
                "",
                "| Model | Real Group | n | P(orig) | P(low_0.6N) | |Δ mean P| (Gate <= 0.15) | Sharpness Slope | Corr r |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in gate2_summary:
            report_lines.append(
                f"| `{row['model']}` | `{row['group']}` | {row['n']} | {row['p_orig']:.4f} | {row['p_low_0.6N']:.4f} | "
                f"**{row['abs_delta']:.4f}** | {row['sharpness_slope']:.4f} | {row['sharpness_corr']:.3f} |"
            )
        report_lines.append("")

    if score_rows:
        scores_csv = ROOT / "results" / "diagnose_frequency_scores.csv"
        with scores_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(score_rows[0].keys()))
            writer.writeheader()
            writer.writerows(score_rows)
        print(f"Saved per-image scores -> {scores_csv}")

        slope_fig = ROOT / "results" / "figures" / "diagnose_sharpness_slope.png"
        plot_sharpness_slopes(
            score_rows,
            slope_fig,
            ["detector_clean", "detector_robust", "v2_detector_ft", "v2_detector"],
        )
        print(f"Saved sharpness slope plot -> {slope_fig}")

    report_path = ROOT / "results" / "diagnose_frequency.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Saved diagnostic report -> {report_path}")


if __name__ == "__main__":
    main()
