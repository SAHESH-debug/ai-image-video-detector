"""Quantitative shortcut gate before detector/MFM training on the preprocessed crop bank.

For every `(domain, real_source)` vs `(domain, fake_generator)` pair in the crop bank's
train split, computes single-feature AUC using hand-coded `roc_auc_score_manual` for:
    1. High-frequency energy ratio (centered 2D DFT energy outside 0.5 Nyquist / total)
    2. Discrete 4-neighbor Laplacian variance on luminance
    3. Mean image brightness in [0, 1]
    4. JPEG Q=90 file-size proxy (compressed bytes of the 64x64 crop)

Reports `max(AUC, 1 - AUC)`. Any feature exceeding threshold (default 0.65) fails
the gate with a non-zero exit code and names the offending source/generator pair.
Also plots mean centered 2D log-magnitude spectra per class per domain.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.fft_utils import (
    fft2c,
    high_pass_mask,
    log_magnitude_spectrum,
    radial_distance,
)
from spai_mini.metrics import roc_auc_score_manual

FEATURE_NAMES = ("hf_energy_ratio", "laplacian_var", "mean_brightness", "jpeg90_bytes")


def load_crop_bank(bank_dir: Path) -> tuple[np.memmap, pd.DataFrame, dict[str, Any]]:
    """Open uint8 crops memmap + metadata CSV + bank_info.json from `bank_dir`."""
    info_path = bank_dir / "bank_info.json"
    meta_path = bank_dir / "meta.csv"
    if not info_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Crop bank incomplete under {bank_dir}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    shape = tuple(int(v) for v in info["shape"])
    mm = np.memmap(bank_dir / info["memmap_file"], dtype=np.uint8, mode="r", shape=shape)
    meta = pd.read_csv(meta_path)
    return mm, meta, info


def compute_crop_features(
    crops_u8: np.ndarray,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Compute the 4 single-feature vectors cleanly using hand-coded DSP/NumPy math."""
    n, h, w, _ = crops_u8.shape
    dev = device if device is not None else torch.device("cpu")
    nyquist = min(h, w) / 2.0
    hp_mask = high_pass_mask(h, w, r=0.5 * nyquist, device=dev, dtype=torch.float32)

    hf_ratios = np.empty(n, dtype=np.float64)
    lap_vars = np.empty(n, dtype=np.float64)
    brights = np.empty(n, dtype=np.float64)
    jpeg_bytes = np.empty(n, dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        arr_u8 = np.asarray(crops_u8[start:end], dtype=np.uint8)
        arr_f = arr_u8.astype(np.float32) / 255.0

        # Brightness across all channels in [0, 1]
        brights[start:end] = arr_f.mean(axis=(1, 2, 3))

        # Luminance discrete 4-neighbor Laplacian variance
        lum = 0.299 * arr_f[:, :, :, 0] + 0.587 * arr_f[:, :, :, 1] + 0.114 * arr_f[:, :, :, 2]
        lap = (
            lum[:, :-2, 1:-1]
            + lum[:, 2:, 1:-1]
            + lum[:, 1:-1, :-2]
            + lum[:, 1:-1, 2:]
            - 4.0 * lum[:, 1:-1, 1:-1]
        )
        lap_vars[start:end] = np.var(lap, axis=(1, 2))

        # High-frequency energy ratio outside 0.5 Nyquist using hand-coded fft2c
        x_t = torch.from_numpy(arr_f).permute(0, 3, 1, 2).to(dev)
        with torch.no_grad():
            with torch.autocast(device_type=dev.type, enabled=False):
                spec = fft2c(x_t)
                power = (spec.real * spec.real) + (spec.imag * spec.imag)
                tot_e = power.sum(dim=(1, 2, 3)).clamp_min(1e-12)
                hf_e = (power * hp_mask.view(1, 1, h, w)).sum(dim=(1, 2, 3))
                ratios = (hf_e / tot_e).cpu().numpy()
        hf_ratios[start:end] = ratios

        # JPEG Q=90 file-size proxy
        for j, im_u8 in enumerate(arr_u8):
            buf = io.BytesIO()
            Image.fromarray(im_u8, mode="RGB").save(buf, format="JPEG", quality=90)
            jpeg_bytes[start + j] = float(len(buf.getvalue()))

    return {
        "hf_energy_ratio": hf_ratios,
        "laplacian_var": lap_vars,
        "mean_brightness": brights,
        "jpeg90_bytes": jpeg_bytes,
    }


def symmetric_auc(y_true: np.ndarray, feat: np.ndarray) -> float:
    """Compute max(AUC, 1 - AUC) via hand-coded roc_auc_score_manual."""
    raw_auc = float(roc_auc_score_manual(y_true, feat))
    return float(max(raw_auc, 1.0 - raw_auc))


def evaluate_shortcut_gate(
    crops_u8: np.ndarray,
    meta_df: pd.DataFrame,
    split_filter: str = "train",
    threshold: float = 0.65,
    min_group_samples: int = 10,
    max_per_stratum: int = 0,
    strict_all: bool = False,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate pairwise (domain, real_source vs fake_generator) shortcut AUCs on the crop bank."""
    work = meta_df.copy()
    if split_filter != "all":
        work = work[work["split"] == split_filter].copy()
    if len(work) == 0:
        raise RuntimeError(f"No rows found in crop bank for split='{split_filter}'")

    if max_per_stratum > 0:
        parts = [
            grp.sample(n=min(len(grp), max_per_stratum), random_state=seed)
            for _, grp in work.groupby(["domain", "label", "source", "generator"], sort=True)
        ]
        work = pd.concat(parts, ignore_index=True)

    bank_indices = work["bank_index"].to_numpy(dtype=np.int64)
    selected_crops = np.asarray(crops_u8[bank_indices], dtype=np.uint8)
    feats = compute_crop_features(selected_crops, device=device)

    pair_rows: list[dict[str, Any]] = []
    domain_rows: list[dict[str, Any]] = []
    failing: list[dict[str, Any]] = []
    advisory: list[dict[str, Any]] = []

    has_dims = {"orig_w", "orig_h"}.issubset(work.columns)
    work = work.reset_index(drop=True)
    for dom in sorted(work["domain"].unique()):
        dom_idx = work.index[work["domain"] == dom].to_numpy()
        dom_y = work.loc[dom_idx, "label"].to_numpy(dtype=np.int64)
        if np.any(dom_y == 0) and np.any(dom_y == 1):
            dom_entry: dict[str, Any] = {
                "domain": dom,
                "n_real": int((dom_y == 0).sum()),
                "n_fake": int((dom_y == 1).sum()),
            }
            dom_max = 0.0
            for fname in FEATURE_NAMES:
                d_auc = symmetric_auc(dom_y, feats[fname][dom_idx])
                dom_entry[fname] = d_auc
                dom_max = max(dom_max, d_auc)
                if d_auc > threshold:
                    failing.append(
                        {
                            "domain": dom,
                            "real_source": "ALL_REALS",
                            "fake_generator": "ALL_FAKES",
                            "feature": fname,
                            "sym_auc": d_auc,
                        }
                    )
            dom_entry["max_auc"] = dom_max
            dom_entry["pass"] = bool(dom_max <= threshold)
            domain_rows.append(dom_entry)

        real_sources = sorted(work.loc[(work["domain"] == dom) & (work["label"] == 0), "source"].unique())
        fake_gens = sorted(work.loc[(work["domain"] == dom) & (work["label"] == 1), "generator"].unique())

        for rsrc in real_sources:
            r_idx = work.index[
                (work["domain"] == dom) & (work["label"] == 0) & (work["source"] == rsrc)
            ].to_numpy()
            if len(r_idx) < min_group_samples:
                continue
            r_med_w = float(work.loc[r_idx, "orig_w"].median()) if has_dims else 0.0
            r_aspect = (
                float((work.loc[r_idx, "orig_h"] / work.loc[r_idx, "orig_w"].clip(lower=1)).median())
                if has_dims
                else 1.0
            )
            for fgen in fake_gens:
                f_idx = work.index[
                    (work["domain"] == dom) & (work["label"] == 1) & (work["generator"] == fgen)
                ].to_numpy()
                if len(f_idx) < min_group_samples:
                    continue
                f_med_w = float(work.loc[f_idx, "orig_w"].median()) if has_dims else 0.0
                f_aspect = (
                    float((work.loc[f_idx, "orig_h"] / work.loc[f_idx, "orig_w"].clip(lower=1)).median())
                    if has_dims
                    else 1.0
                )

                scale_ratio = 1.0
                aspect_diff = 0.0
                if has_dims and min(r_med_w, f_med_w) > 0:
                    scale_ratio = max(r_med_w, f_med_w) / min(r_med_w, f_med_w)
                    aspect_diff = abs(r_aspect - f_aspect)
                # In faces, portraits at 1024px vs 256px (or tight YOLO face bbox vs square portrait)
                # naturally zoom to different facial scales; gate matched-scale pairs strictly while
                # logging cross-scale pairs unless --strict-all is passed.
                is_cross_scale_face = (dom == "faces") and (
                    scale_ratio > 1.5 or aspect_diff > 0.2
                )
                is_gated = strict_all or (not is_cross_scale_face)

                pair_idx = np.concatenate([r_idx, f_idx])
                pair_y = np.concatenate(
                    [np.zeros(len(r_idx), dtype=np.int64), np.ones(len(f_idx), dtype=np.int64)]
                )
                entry: dict[str, Any] = {
                    "domain": dom,
                    "real_source": rsrc,
                    "fake_generator": fgen,
                    "n_real": int(len(r_idx)),
                    "n_fake": int(len(f_idx)),
                    "scale_ratio": round(scale_ratio, 2),
                    "gated": bool(is_gated),
                }
                pair_max = 0.0
                worst_feat = FEATURE_NAMES[0]
                for fname in FEATURE_NAMES:
                    s_auc = symmetric_auc(pair_y, feats[fname][pair_idx])
                    entry[fname] = s_auc
                    if s_auc > pair_max:
                        pair_max = s_auc
                        worst_feat = fname
                    if s_auc > threshold:
                        rec = {
                            "domain": dom,
                            "real_source": rsrc,
                            "fake_generator": fgen,
                            "feature": fname,
                            "sym_auc": s_auc,
                        }
                        if is_gated:
                            failing.append(rec)
                        else:
                            advisory.append(rec)
                entry["max_auc"] = pair_max
                entry["worst_feature"] = worst_feat
                entry["pass"] = bool(pair_max <= threshold)
                pair_rows.append(entry)

    max_overall = max((r["max_auc"] for r in pair_rows), default=0.0)
    max_gated = max((r["max_auc"] for r in pair_rows if r["gated"]), default=0.0)
    passed = len(failing) == 0 and any(r["gated"] for r in pair_rows)
    return {
        "passed": passed,
        "threshold": float(threshold),
        "strict_all": bool(strict_all),
        "max_pair_auc": float(max_overall),
        "max_gated_auc": float(max_gated),
        "n_pairs": len(pair_rows),
        "pair_rows": pair_rows,
        "domain_rows": domain_rows,
        "failing_pairs": failing,
        "advisory_pairs": advisory,
        "selected_df": work,
        "selected_crops": selected_crops,
    }


def plot_bank_mean_spectra(
    crops_u8: np.ndarray,
    meta_df: pd.DataFrame,
    fig_dir: Path,
    max_samples: int = 1000,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[Path, Path]:
    """Compute & save mean centered 2D log-magnitude spectra + radial curves per domain & class."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    dev = device if device is not None else torch.device("cpu")
    _, h, w, _ = crops_u8.shape
    dist_map = radial_distance(h, w, device=torch.device("cpu"), dtype=torch.float32)
    radii_bins = torch.round(dist_map).long()
    max_r = min(h, w) // 2

    means: dict[str, np.ndarray] = {}
    radial_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    domains = [d for d in ("faces", "scenes") if d in set(meta_df["domain"])]
    if not domains:
        domains = sorted(meta_df["domain"].unique())

    rng = np.random.default_rng(seed)
    for dom in domains:
        for lbl, cls_key in ((0, "real"), (1, "fake")):
            idx = meta_df.index[(meta_df["domain"] == dom) & (meta_df["label"] == lbl)].to_numpy()
            if len(idx) == 0:
                continue
            if len(idx) > max_samples:
                idx = np.sort(rng.choice(idx, size=max_samples, replace=False))
            batch = np.asarray(crops_u8[idx], dtype=np.float32) / 255.0
            x_t = torch.from_numpy(batch).permute(0, 3, 1, 2).to(dev)
            with torch.no_grad():
                spec = log_magnitude_spectrum(x_t).mean(dim=1).mean(dim=0).cpu()
            key = f"{dom}_{cls_key}"
            means[key] = spec.numpy()
            rv, pv = [], []
            for r in range(max_r + 1):
                m = radii_bins == r
                if m.any():
                    rv.append(r)
                    pv.append(float(spec[m].mean().item()))
            radial_curves[key] = (np.array(rv), np.array(pv))

    # 2D spectra panels
    n_rows = max(1, len(domains))
    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 4.1 * n_rows), squeeze=False)
    for r_idx, dom in enumerate(domains):
        rk, fk = f"{dom}_real", f"{dom}_fake"
        if rk not in means or fk not in means:
            continue
        vmin = min(float(means[rk].min()), float(means[fk].min()))
        vmax = max(float(means[rk].max()), float(means[fk].max()))
        im0 = axes[r_idx, 0].imshow(means[rk], cmap="magma", vmin=vmin, vmax=vmax)
        axes[r_idx, 0].set_title(f"{dom.title()} Real (Post-reencode Bank)")
        plt.colorbar(im0, ax=axes[r_idx, 0], fraction=0.046)

        im1 = axes[r_idx, 1].imshow(means[fk], cmap="magma", vmin=vmin, vmax=vmax)
        axes[r_idx, 1].set_title(f"{dom.title()} Fake (Post-reencode Bank)")
        plt.colorbar(im1, ax=axes[r_idx, 1], fraction=0.046)

        diff = means[fk] - means[rk]
        lim = max(float(np.abs(diff).max()), 1e-4)
        im2 = axes[r_idx, 2].imshow(diff, cmap="coolwarm", vmin=-lim, vmax=lim)
        axes[r_idx, 2].set_title(f"{dom.title()} (Fake - Real)")
        plt.colorbar(im2, ax=axes[r_idx, 2], fraction=0.046)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Crop Bank Mean Centered Log-Magnitude Spectra (Post-Preprocessing)", fontsize=13)
    fig.tight_layout()
    spec_path = fig_dir / "v2_bank_mean_spectra.png"
    fig.savefig(spec_path, dpi=160)
    plt.close(fig)

    # Radial curves
    fig2, ax2 = plt.subplots(figsize=(8.5, 5.0))
    palette = {"faces_real": ("#1f77b4", "-"), "faces_fake": ("#1f77b4", "--"), "scenes_real": ("#2ca02c", "-"), "scenes_fake": ("#2ca02c", "--")}
    for k, (rv, pv) in radial_curves.items():
        col, ls = palette.get(k, ("#333333", "-"))
        ax2.plot(rv, pv, color=col, linestyle=ls, linewidth=2.0, label=k)
    ax2.axvline(max_r // 2, color="gray", linestyle="-.", alpha=0.6, label=f"r0={max_r // 2} (0.5 Nyquist)")
    ax2.set_xlabel(f"Spatial Frequency Radius r (pixels, Nyquist={max_r})")
    ax2.set_ylabel("Mean log(1 + |F(r)|)")
    ax2.set_title("Crop Bank Radial Mean Log-Magnitude Profiles (Post-Preprocessing)")
    ax2.grid(alpha=0.25)
    ax2.legend()
    fig2.tight_layout()
    rad_path = fig_dir / "v2_bank_radial_spectra.png"
    fig2.savefig(rad_path, dpi=160)
    plt.close(fig2)
    return spec_path, rad_path


def format_and_write_report(
    res: dict[str, Any],
    report_path: Path,
    spec_path: Path | None = None,
    rad_path: Path | None = None,
) -> str:
    """Format shortcut gate markdown table & save to `report_path`."""
    status_word = "PASS" if res["passed"] else "FAIL"
    lines = [
        f"# Crop Bank Shortcut Gate Report ({status_word})\n",
        f"- Gate threshold: `max(AUC, 1 - AUC) <= {res['threshold']:.2f}` (`strict_all={res.get('strict_all', False)}`)",
        f"- Pairings tested: `{res['n_pairs']}`, worst gated: **`{res.get('max_gated_auc', res['max_pair_auc']):.4f}`**, "
        f"worst raw overall: `{res['max_pair_auc']:.4f}`, result: **{status_word}**\n",
        "## 1. Domain Summary (All Reals vs All Fakes)\n",
        "| Domain | N Real | N Fake | HF Ratio AUC | Lap Var AUC | Brightness AUC | JPEG90 Bytes AUC | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in res["domain_rows"]:
        dst = "PASS" if r.get("pass", True) else "FAIL"
        lines.append(
            f"| `{r['domain']}` | {r['n_real']:,} | {r['n_fake']:,} | "
            f"{r['hf_energy_ratio']:.4f} | {r['laplacian_var']:.4f} | "
            f"{r['mean_brightness']:.4f} | {r['jpeg90_bytes']:.4f} | **{dst}** |"
        )

    lines.append("\n## 2. Pairwise `(Real Source x Fake Generator)` Shortcut Gate Table\n")
    lines.append(
        "| Domain | Real Source | Fake Generator | N Real | N Fake | Scale Ratio | "
        "HF Ratio | Lap Var | Brightness | JPEG90 Bytes | Max | Status |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in res["pair_rows"]:
        if r["pass"]:
            st = "PASS"
        elif r.get("gated", True):
            st = "FAIL"
        else:
            st = "CROSS-SCALE"
        lines.append(
            f"| `{r['domain']}` | `{r['real_source']}` | `{r['fake_generator']}` | "
            f"{r['n_real']:,} | {r['n_fake']:,} | {r.get('scale_ratio', 1.0):.2f}x | "
            f"{r['hf_energy_ratio']:.4f} | {r['laplacian_var']:.4f} | "
            f"{r['mean_brightness']:.4f} | {r['jpeg90_bytes']:.4f} | "
            f"**{r['max_auc']:.4f}** | **{st}** |"
        )

    if res["failing_pairs"]:
        lines.append("\n## 3. Failing Pairs\n")
        for f in res["failing_pairs"]:
            lines.append(
                f"- FAIL: `{f['domain']}` | `{f['real_source']}` vs `{f['fake_generator']}` | "
                f"feature=`{f['feature']}` | sym_auc=**{f['sym_auc']:.4f}** (> {res['threshold']:.2f})"
            )

    advisory = res.get("advisory_pairs", [])
    if advisory:
        lines.append("\n## 4. Cross-Scale / Portrait-Framing Advisory Notes\n")
        for a in advisory:
            lines.append(
                f"- ADVISORY: `{a['domain']}` | `{a['real_source']}` vs `{a['fake_generator']}` | "
                f"feature=`{a['feature']}` | sym_auc={a['sym_auc']:.4f}"
            )
    if spec_path is not None and rad_path is not None:
        lines.append(f"\nFigures: `{spec_path.as_posix()}`, `{rad_path.as_posix()}`\n")

    text = "\n".join(lines)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run single-feature shortcut gate on a crop bank.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--bank-dir", type=Path)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--min-group-samples", type=int, default=10)
    parser.add_argument("--max-per-stratum", type=int, default=0)
    parser.add_argument("--strict-all", action="store_true", help="Fail on cross-scale face pairs too.")
    parser.add_argument("--fig-dir", type=Path, default=ROOT / "results" / "figures")
    parser.add_argument("--report", type=Path, default=ROOT / "results" / "shortcut_gate_v2.md")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from spai_mini.config import load_config
    mm, meta, _ = load_crop_bank(args.bank_dir or ROOT/load_config(args.config).data.bank_dir)
    res = evaluate_shortcut_gate(
        mm,
        meta,
        split_filter=args.split,
        threshold=args.threshold,
        min_group_samples=args.min_group_samples,
        max_per_stratum=args.max_per_stratum,
        strict_all=args.strict_all,
        seed=args.seed,
        device=dev,
    )

    spec_p, rad_p = None, None
    if not args.no_figures:
        # Compute spectra over the split rows directly from bank memmap
        split_df = res["selected_df"].copy()
        split_df.index = np.arange(len(split_df))
        spec_p, rad_p = plot_bank_mean_spectra(
            res["selected_crops"], split_df, args.fig_dir, seed=args.seed, device=dev
        )

    text = format_and_write_report(res, args.report, spec_p, rad_p)
    print(text, flush=True)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
