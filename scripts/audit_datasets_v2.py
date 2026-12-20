"""Step 2 Data Audit, Manifest Builder, Shortcut Audit & Mean Log-Spectra Generator for 64x64 Mini-SPAI v2.

Reads extracted per-shard/source manifests under `data/raw_v2/_manifests/*.csv`, constructs balanced
multi-domain splits (`data/csv/v2_*.csv` with exact columns `path,label,domain,source,generator,split`),
computes raw (pre-preprocessing) format/size/JPEG-quality distributions, runs a manual PyTorch logistic
regression shortcut check on log-FFT magnitude within each domain, and plots mean 2D/radial spectra.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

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

from spai_mini.fft_utils import log_magnitude_spectrum, radial_distance
from spai_mini.metrics import accuracy_score_manual, roc_auc_score_manual
from spai_mini.optim import ManualAdamW, bce_with_logits_manual


CSV_COLUMNS = ["path", "label", "domain", "source", "generator", "split"]
# Pre-downscaled or small fixed/thumbnail real sources reserved for MFM pretraining only (never detector train/val/test):
# - tiny_imagenet: 64x64 JPEG thumbnails
# - imagenet64: 64x64 PNG box-downscaled images
# - eren_celeba_real: low-res standard CelebA crops (~137x185, min W=61 < 64)
MFM_ONLY_REAL_SOURCES = {"tiny_imagenet", "imagenet64", "eren_celeba_real"}
# Intrinsically ultra-smooth generator (Laplacian var 10x lower than real photos, 0.804 shortcut AUC);
# move to unseen evaluation so detector cannot learn "blurry/smooth = fake".
UNSEEN_EXTRA_GENERATORS = {"scene_glide"}


def load_all_raw_manifests(manifests_dir: Path) -> pd.DataFrame:
    csv_files = sorted(manifests_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No manifest CSVs found in {manifests_dir}")
    dfs = [pd.read_csv(p, dtype={"group_id": str}) for p in csv_files]
    df = pd.concat(dfs, ignore_index=True)
    df["group_id"] = df["group_id"].fillna("").astype(str)
    # Deduplicate by path just in case
    df = df.drop_duplicates(subset=["path"]).reset_index(drop=True)
    return df


def _assign_group_splits(
    sub_df: pd.DataFrame,
    target_n: int,
    train_frac: float = 0.72,
    val_frac: float = 0.14,
    rng: random.Random | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministically assign train/val/test preserving group_id boundaries and pre-existing splits when present."""
    if rng is None:
        rng = random.Random(42)

    # Check if sub_df already has native train/val/test assignments from source (e.g. naatee or 140k-faces)
    native_splits = set(sub_df["orig_split"].unique())
    if native_splits.issuperset({"train", "val", "test"}) and len(sub_df) > 0:
        tr = sub_df[sub_df["orig_split"] == "train"].copy()
        va = sub_df[sub_df["orig_split"] == "val"].copy()
        te = sub_df[sub_df["orig_split"] == "test"].copy()
        # Subsample proportionally up to target_n while keeping val/test meaningful
        if target_n < len(sub_df):
            tr_cap = max(1, int(round(target_n * train_frac)))
            va_cap = max(1, int(round(target_n * val_frac)))
            te_cap = max(1, target_n - tr_cap - va_cap)
            tr = tr.sample(n=min(len(tr), tr_cap), random_state=42)
            va = va.sample(n=min(len(va), va_cap), random_state=43)
            te = te.sample(n=min(len(te), te_cap), random_state=44)
        return tr, va, te

    # Otherwise split cleanly by group_id (or row index if group_id empty)
    df = sub_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    if target_n < len(df):
        # Take target_n across groups cleanly
        groups_all = {}
        for idx, gid in enumerate(df["group_id"]):
            key = gid if gid else f"row_{idx}"
            groups_all.setdefault(key, []).append(idx)
        kept_idx = []
        keys = list(groups_all.keys())
        rng.shuffle(keys)
        for k in keys:
            kept_idx.extend(groups_all[k])
            if len(kept_idx) >= target_n:
                break
        df = df.iloc[kept_idx[:target_n]].reset_index(drop=True)

    groups: dict[str, list[int]] = {}
    for idx, gid in enumerate(df["group_id"]):
        key = gid if gid else f"row_{idx}"
        groups.setdefault(key, []).append(idx)

    group_keys = list(groups.keys())
    rng.shuffle(group_keys)
    n_tot = len(df)
    n_tr = int(round(n_tot * train_frac))
    n_va = int(round(n_tot * val_frac))

    tr_idx, va_idx, te_idx = [], [], []
    for k in group_keys:
        idxs = groups[k]
        if len(tr_idx) < n_tr:
            tr_idx.extend(idxs)
        elif len(va_idx) < n_va:
            va_idx.extend(idxs)
        else:
            te_idx.extend(idxs)
    return df.iloc[tr_idx].copy(), df.iloc[va_idx].copy(), df.iloc[te_idx].copy()


def build_splits_and_csvs(
    raw_df: pd.DataFrame,
    out_csv_dir: Path,
    realworld_dir: Path,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Build balanced faces + scenes splits, MFM reals pool, unseen eval set, and calibration set."""
    rng = random.Random(seed)
    out_csv_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exclude MFM-only pre-downscaled/low-res real fillers and held-out generators from detector pool
    filler_df = raw_df[(raw_df["source"].isin(MFM_ONLY_REAL_SOURCES)) & (raw_df["label"] == 0) & (raw_df["orig_split"] == "train")].copy()
    sub64_mask = (raw_df["width"] < 64) | (raw_df["height"] < 64)
    eligible_df = raw_df[(~raw_df["source"].isin(MFM_ONLY_REAL_SOURCES)) & (~sub64_mask)].copy()
    is_unseen = (eligible_df["orig_split"] == "unseen") | (
        eligible_df["generator"].isin(UNSEEN_EXTRA_GENERATORS)
    )
    unseen_raw = eligible_df[is_unseen].copy()
    pool_df = eligible_df[~is_unseen].copy()

    # Track split assignments cleanly
    train_parts, val_parts, test_parts = [], [], []

    # --- FACES DOMAIN ---
    faces_fake_pool = pool_df[(pool_df["domain"] == "faces") & (pool_df["label"] == 1)]
    faces_fake_gens = sorted(faces_fake_pool["generator"].unique())
    face_fake_tr, face_fake_va, face_fake_te = [], [], []
    for gen in faces_fake_gens:
        sub = faces_fake_pool[faces_fake_pool["generator"] == gen]
        cap = min(len(sub), 1350)
        tr, va, te = _assign_group_splits(sub, cap, rng=rng)
        face_fake_tr.append(tr)
        face_fake_va.append(va)
        face_fake_te.append(te)

    f_fake_tr_df = pd.concat(face_fake_tr, ignore_index=True) if face_fake_tr else pd.DataFrame(columns=raw_df.columns)
    f_fake_va_df = pd.concat(face_fake_va, ignore_index=True) if face_fake_va else pd.DataFrame(columns=raw_df.columns)
    f_fake_te_df = pd.concat(face_fake_te, ignore_index=True) if face_fake_te else pd.DataFrame(columns=raw_df.columns)

    # Match full/medium-resolution real faces (>=256px: CelebA-HQ 1024px + FFHQ-256)
    # Note: low-res eren_celeba_real (~137x185) is already isolated in MFM_ONLY_REAL_SOURCES.
    faces_real_pool = pool_df[(pool_df["domain"] == "faces") & (pool_df["label"] == 0)]
    celeba_sub = faces_real_pool[faces_real_pool["source"] == "celeba_hq"]
    ffhq_sub = faces_real_pool[faces_real_pool["source"] == "ffhq_256"]
    other_face_real = faces_real_pool[
        ~faces_real_pool["source"].isin(["celeba_hq", "ffhq_256"])
    ]
    if len(celeba_sub) == 0 and len(ffhq_sub) == 0 and len(other_face_real) > 0:
        celeba_sub = other_face_real
    elif len(other_face_real) > 0:
        ffhq_sub = pd.concat([ffhq_sub, other_face_real], ignore_index=True)

    c_tr, c_va, c_te = _assign_group_splits(celeba_sub, len(celeba_sub), rng=rng)
    f_tr, f_va, f_te = _assign_group_splits(ffhq_sub, len(ffhq_sub), rng=rng)

    def _sample_balanced_two(a_df: pd.DataFrame, b_df: pd.DataFrame, need: int, rs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        if need <= 0:
            return a_df.iloc[:0], pd.concat([a_df, b_df], ignore_index=True)
        half = need // 2
        take_a = min(len(a_df), half)
        take_b = min(len(b_df), need - take_a)
        if take_a + take_b < need and take_a < len(a_df):
            take_a = min(len(a_df), need - take_b)
        sa = a_df.sample(n=take_a, random_state=rs) if take_a > 0 else a_df.iloc[:0]
        sb = b_df.sample(n=take_b, random_state=rs + 1) if take_b > 0 else b_df.iloc[:0]
        chosen = pd.concat([sa, sb], ignore_index=True)
        rem = pd.concat([a_df.drop(sa.index), b_df.drop(sb.index)], ignore_index=True)
        return chosen, rem

    f_real_tr_df, rem_f_tr = _sample_balanced_two(c_tr, f_tr, len(f_fake_tr_df), seed + 10)
    f_real_va_df, rem_f_va = _sample_balanced_two(c_va, f_va, len(f_fake_va_df), seed + 20)
    f_real_te_df, rem_f_te = _sample_balanced_two(c_te, f_te, len(f_fake_te_df), seed + 30)

    # Also ensure 1:1 balance inside faces splits even if real count < fake count
    if len(f_real_tr_df) < len(f_fake_tr_df):
        f_fake_tr_df = f_fake_tr_df.sample(n=len(f_real_tr_df), random_state=seed + 15)
    if len(f_real_va_df) < len(f_fake_va_df):
        f_fake_va_df = f_fake_va_df.sample(n=len(f_real_va_df), random_state=seed + 25)
    if len(f_real_te_df) < len(f_fake_te_df):
        f_fake_te_df = f_fake_te_df.sample(n=len(f_real_te_df), random_state=seed + 35)

    train_parts.extend([f_real_tr_df, f_fake_tr_df])
    val_parts.extend([f_real_va_df, f_fake_va_df])
    test_parts.extend([f_real_te_df, f_fake_te_df])

    # --- SCENES DOMAIN ---
    scenes_fake_pool = pool_df[(pool_df["domain"] == "scenes") & (pool_df["label"] == 1)]
    scenes_fake_gens = sorted(scenes_fake_pool["generator"].unique())
    s_fake_tr_list, s_fake_va_list, s_fake_te_list = [], [], []
    for gen in scenes_fake_gens:
        sub = scenes_fake_pool[scenes_fake_pool["generator"] == gen]
        cap = min(len(sub), 1020)
        tr, va, te = _assign_group_splits(sub, cap, rng=rng)
        s_fake_tr_list.append(tr)
        s_fake_va_list.append(va)
        s_fake_te_list.append(te)

    s_fake_tr_df = pd.concat(s_fake_tr_list, ignore_index=True) if s_fake_tr_list else pd.DataFrame(columns=raw_df.columns)
    s_fake_va_df = pd.concat(s_fake_va_list, ignore_index=True) if s_fake_va_list else pd.DataFrame(columns=raw_df.columns)
    s_fake_te_df = pd.concat(s_fake_te_list, ignore_index=True) if s_fake_te_list else pd.DataFrame(columns=raw_df.columns)

    scenes_real_pool = pool_df[(pool_df["domain"] == "scenes") & (pool_df["label"] == 0)]
    sr_tr_all, sr_va_all, sr_te_all = _assign_group_splits(scenes_real_pool, len(scenes_real_pool), rng=rng)

    def _cap_df(df_in: pd.DataFrame, n: int, rs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        if len(df_in) <= n:
            return df_in.copy(), df_in.iloc[:0].copy()
        samp = df_in.sample(n=n, random_state=rs)
        return samp.copy(), df_in.drop(samp.index).copy()

    # Guarantee exact 1:1 balance in each split even if real or fake is the limiting side
    n_s_tr = min(len(sr_tr_all), len(s_fake_tr_df))
    n_s_va = min(len(sr_va_all), len(s_fake_va_df))
    n_s_te = min(len(sr_te_all), len(s_fake_te_df))
    s_real_tr_df, rem_s_tr = _cap_df(sr_tr_all, n_s_tr, seed + 40)
    s_real_va_df, rem_s_va = _cap_df(sr_va_all, n_s_va, seed + 50)
    s_real_te_df, rem_s_te = _cap_df(sr_te_all, n_s_te, seed + 60)
    s_fake_tr_df, _ = _cap_df(s_fake_tr_df, n_s_tr, seed + 41)
    s_fake_va_df, _ = _cap_df(s_fake_va_df, n_s_va, seed + 51)
    s_fake_te_df, _ = _cap_df(s_fake_te_df, n_s_te, seed + 61)

    train_parts.extend([s_real_tr_df, s_fake_tr_df])
    val_parts.extend([s_real_va_df, s_fake_va_df])
    test_parts.extend([s_real_te_df, s_fake_te_df])

    train_df = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df = pd.concat(val_parts, ignore_index=True).sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    test_df = pd.concat(test_parts, ignore_index=True).sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    # --- GLOBAL PER-GENERATOR <= 15% CHECK ON FAKES ---
    all_fakes = pd.concat([train_df, val_df, test_df], ignore_index=True)
    all_fakes = all_fakes[all_fakes["label"] == 1]
    if len(all_fakes) > 0:
        shares = all_fakes["generator"].value_counts(normalize=True)
        max_share = float(shares.max())
        if max_share > 0.16:
            print(f"[warn] Max generator fake share is {max_share:.3f} (>0.15): {shares.to_dict()}")

    # --- CALIBRATION SPLIT (auxiliary public calibration from OpenFakeTiny + AIGC-Bench; COCO kept 100% in unseen!) ---
    calib_parts = []
    unseen_keep_parts = []
    for src, grp in unseen_raw.groupby("source", sort=False):
        if src in ("openfake_reddit", "df40_val", "aigc_benchmark"):
            # Hold out 30-40 samples strictly for auxiliary calibration; COCO val2017 stays 100% held out
            n_cal = min(len(grp), 40, max(10, len(grp) // 25))
            cal = grp.sample(n=n_cal, random_state=seed + 100)
            rest = grp.drop(cal.index)
            calib_parts.append(cal)
            unseen_keep_parts.append(rest)
        else:
            unseen_keep_parts.append(grp)

    calib_df = pd.concat(calib_parts, ignore_index=True) if calib_parts else unseen_raw.iloc[:0].copy()
    calib_df["split"] = "calib"

    unseen_df = pd.concat(unseen_keep_parts, ignore_index=True) if unseen_keep_parts else unseen_raw.iloc[:0].copy()
    unseen_df["split"] = "unseen"

    # --- STAGE B1 MFM PRETRAINING REALS POOL (faces + scenes train reals + spare reals + pre-downscaled fillers) ---
    mfm_sources = [
        train_df[train_df["label"] == 0],
        rem_f_tr[rem_f_tr["label"] == 0] if len(rem_f_tr) else rem_f_tr,
        rem_s_tr[rem_s_tr["label"] == 0] if len(rem_s_tr) else rem_s_tr,
        filler_df[filler_df["label"] == 0],
    ]
    mfm_df = pd.concat(mfm_sources, ignore_index=True).drop_duplicates(subset=["path"]).reset_index(drop=True)
    # Keep at most 300k cleanly stratified/shuffled
    if len(mfm_df) > 300000:
        mfm_df = mfm_df.sample(n=300000, random_state=seed + 7)
    mfm_df["split"] = "mfm_train"

    # Save exact schema `path,label,domain,source,generator,split`
    splits = {
        "v2_train": train_df[CSV_COLUMNS],
        "v2_val": val_df[CSV_COLUMNS],
        "v2_test": test_df[CSV_COLUMNS],
        "v2_unseen_eval": unseen_df[CSV_COLUMNS],
        "v2_unseen": unseen_df[CSV_COLUMNS],
        "v2_calib": calib_df[CSV_COLUMNS],
        "v2_mfm_train": mfm_df[CSV_COLUMNS],
    }
    all_df = pd.concat([splits[k] for k in ("v2_train", "v2_val", "v2_test", "v2_unseen_eval", "v2_calib")], ignore_index=True)
    splits["v2_all"] = all_df

    for name, df_out in splits.items():
        df_out.to_csv(out_csv_dir / f"{name}.csv", index=False)

    return splits


def load_resized_64_tensor(path_str: str) -> torch.Tensor:
    """Load an image and deterministically resize/center-crop to 64x64 float32 [0, 1] CHW tensor."""
    with Image.open(path_str) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w != h:
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            im = im.crop((left, top, left + side, top + side))
        if im.size != (64, 64):
            im = im.resize((64, 64), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def run_manual_fft_shortcut_check(
    df_split: pd.DataFrame,
    raw_df: pd.DataFrame,
    domain: str,
    max_per_class: int = 800,
    seed: int = 42,
) -> dict[str, float]:
    """Within-domain logistic regression on raw deterministic-64x64 log-FFT magnitude using hand-written math."""
    sub = df_split[df_split["domain"] == domain]
    pos = sub[sub["label"] == 1]
    neg = sub[sub["label"] == 0]
    if len(pos) < 50 or len(neg) < 50:
        return {"n": 0, "acc": float("nan"), "auc": float("nan")}

    n_each = min(max_per_class, len(pos), len(neg))
    pos_s = pos.sample(n=n_each, random_state=seed)
    neg_s = neg.sample(n=n_each, random_state=seed)
    both = pd.concat([pos_s, neg_s], ignore_index=True).sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)

    # Extract 3x64x64 or radial/log-FFT magnitude features
    imgs = torch.stack([load_resized_64_tensor(p) for p in both["path"]])
    with torch.no_grad():
        # log_magnitude_spectrum operates in float32 outside autocast on fft2c(imgs) -> (B, 3, 64, 64)
        spec = log_magnitude_spectrum(imgs)
        # Flatten luminance/mean-channel spectrum (B, 64*64) to keep feature count compact & interpretable
        feats = spec.mean(dim=1).reshape(len(both), -1)

    y = torch.tensor(both["label"].to_numpy(dtype=np.float32))
    # Stratified 75/25 train/test split via numpy permutation
    np_rng = np.random.default_rng(seed)
    pos_idx = np.where(y.numpy() == 1)[0]
    neg_idx = np.where(y.numpy() == 0)[0]
    np_rng.shuffle(pos_idx)
    np_rng.shuffle(neg_idx)
    tr_idx = np.concatenate([pos_idx[: int(0.75 * len(pos_idx))], neg_idx[: int(0.75 * len(neg_idx))]])
    te_idx = np.concatenate([pos_idx[int(0.75 * len(pos_idx)) :], neg_idx[int(0.75 * len(neg_idx)) :]])

    x_tr = feats[tr_idx]
    x_te = feats[te_idx]
    y_tr = y[tr_idx]
    y_te = y[te_idx]

    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-5)
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std

    # Manual linear logistic model trained with bce_with_logits_manual + ManualAdamW
    w = torch.nn.Parameter(torch.zeros(x_tr.shape[1], 1, dtype=torch.float32))
    b = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    opt = ManualAdamW([w, b], lr=2e-2, weight_decay=1e-2)
    for _ in range(180):
        opt.zero_grad()
        logits = (x_tr @ w).squeeze(1) + b
        loss = bce_with_logits_manual(logits, y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        te_logits = (x_te @ w).squeeze(1) + b
        probs = torch.sigmoid(te_logits).numpy()
        y_np = y_te.numpy().astype(np.int64)
        auc = float(roc_auc_score_manual(y_np, probs))
        acc = float(accuracy_score_manual(y_np, (probs >= 0.5).astype(np.int64)))

    return {"n_total": int(len(both)), "n_test": int(len(y_np)), "acc": acc, "auc": auc}


def compute_and_plot_mean_spectra(
    df_pool: pd.DataFrame,
    youtube_paths: list[Path],
    fig_dir: Path,
    max_samples: int = 800,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Compute mean centered 64x64 log-magnitude spectra & radial profiles per domain and class."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    means: dict[str, np.ndarray] = {}
    radial_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    dist_map = radial_distance(64, 64, device=torch.device("cpu"), dtype=torch.float32)
    radii_bins = torch.round(dist_map).long()
    max_r = 32

    groups = [
        ("faces_real", df_pool[(df_pool["domain"] == "faces") & (df_pool["label"] == 0)]),
        ("faces_fake", df_pool[(df_pool["domain"] == "faces") & (df_pool["label"] == 1)]),
        ("scenes_real", df_pool[(df_pool["domain"] == "scenes") & (df_pool["label"] == 0)]),
        ("scenes_fake", df_pool[(df_pool["domain"] == "scenes") & (df_pool["label"] == 1)]),
    ]

    for key, sub in groups:
        if len(sub) == 0:
            continue
        samp = sub.sample(n=min(len(sub), max_samples), random_state=seed)
        imgs = torch.stack([load_resized_64_tensor(p) for p in samp["path"]])
        with torch.no_grad():
            spec = log_magnitude_spectrum(imgs).mean(dim=1)  # (N, 64, 64)
            mean_2d = spec.mean(dim=0)  # (64, 64)
        means[key] = mean_2d.numpy()
        prof = []
        r_vals = []
        for r in range(max_r + 1):
            m = radii_bins == r
            if m.any():
                r_vals.append(r)
                prof.append(float(mean_2d[m].mean().item()))
        radial_curves[key] = (np.array(r_vals), np.array(prof))

    if youtube_paths:
        imgs_yt = torch.stack([load_resized_64_tensor(str(p)) for p in youtube_paths])
        with torch.no_grad():
            spec_yt = log_magnitude_spectrum(imgs_yt).mean(dim=1).mean(dim=0)
        means["youtube_real"] = spec_yt.numpy()
        prof, r_vals = [], []
        for r in range(max_r + 1):
            m = radii_bins == r
            if m.any():
                r_vals.append(r)
                prof.append(float(spec_yt[m].mean().item()))
        radial_curves["youtube_real"] = (np.array(r_vals), np.array(prof))

    # Plot 1: 2x3 mean 2D log-magnitude spectra + Fake-Real residuals
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    rows_meta = [("faces", "Faces"), ("scenes", "Scenes")]
    for r_idx, (dom_key, dom_title) in enumerate(rows_meta):
        real_k, fake_k = f"{dom_key}_real", f"{dom_key}_fake"
        if real_k not in means or fake_k not in means:
            continue
        vmin = min(means[real_k].min(), means[fake_k].min())
        vmax = max(means[real_k].max(), means[fake_k].max())
        im0 = axes[r_idx, 0].imshow(means[real_k], cmap="magma", vmin=vmin, vmax=vmax)
        axes[r_idx, 0].set_title(f"{dom_title} Real (Mean log|F|)")
        plt.colorbar(im0, ax=axes[r_idx, 0], fraction=0.046)

        im1 = axes[r_idx, 1].imshow(means[fake_k], cmap="magma", vmin=vmin, vmax=vmax)
        axes[r_idx, 1].set_title(f"{dom_title} Fake (Mean log|F|)")
        plt.colorbar(im1, ax=axes[r_idx, 1], fraction=0.046)

        diff = means[fake_k] - means[real_k]
        lim = max(abs(diff.min()), abs(diff.max()), 1e-4)
        im2 = axes[r_idx, 2].imshow(diff, cmap="coolwarm", vmin=-lim, vmax=lim)
        axes[r_idx, 2].set_title(f"{dom_title} (Fake - Real)")
        plt.colorbar(im2, ax=axes[r_idx, 2], fraction=0.046)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("64x64 Mean Centered Log-Magnitude Spectra by Domain & Class (Pre-to_64)", fontsize=13)
    fig.tight_layout()
    fig.savefig(fig_dir / "v2_mean_spectra_domains.png", dpi=160)
    plt.close(fig)

    # Plot 2: 1D Radial log-magnitude curves
    fig2, ax2 = plt.subplots(figsize=(8.5, 5.2))
    styles = {
        "faces_real": dict(color="#1f77b4", linestyle="-", linewidth=2.2, label="Faces Real"),
        "faces_fake": dict(color="#1f77b4", linestyle="--", linewidth=2.0, label="Faces Fake"),
        "scenes_real": dict(color="#2ca02c", linestyle="-", linewidth=2.2, label="Scenes Real"),
        "scenes_fake": dict(color="#2ca02c", linestyle="--", linewidth=2.0, label="Scenes Fake"),
        "youtube_real": dict(color="#d62728", linestyle=":", linewidth=2.2, label=f"YouTube Real (n={len(youtube_paths)})"),
    }
    for k, (rv, pv) in radial_curves.items():
        ax2.plot(rv, pv, **styles.get(k, {"label": k}))
    ax2.axvline(16, color="gray", linestyle="-.", alpha=0.6, label="Default r0=16 (0.5 Nyquist)")
    ax2.set_xlabel("Spatial Frequency Radius r (pixels, Nyquist = 32)")
    ax2.set_ylabel("Mean log(1 + |F(r)|)")
    ax2.set_title("Radial Mean Log-Magnitude Profiles (64x64 Deterministic Resize)")
    ax2.grid(alpha=0.25)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(fig_dir / "v2_radial_spectra_profile.png", dpi=160)
    plt.close(fig2)

    return means


def write_audit_report(
    report_path: Path,
    raw_df: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    shortcuts: dict[str, dict[str, float]],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Step 2 Dataset Verification & Raw Data Audit (64x64 Mini-SPAI v2)\n"]

    # 1. Split counts
    lines.append("## 1. Split Sizes & Domain Balance\n")
    lines.append("| Split | Total | Faces Real | Faces Fake | Scenes Real | Scenes Fake | Mixed/Other |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for sname in ("v2_train", "v2_val", "v2_test", "v2_unseen_eval", "v2_calib", "v2_mfm_train"):
        d = splits[sname]
        fr = int(((d["domain"] == "faces") & (d["label"] == 0)).sum())
        ff = int(((d["domain"] == "faces") & (d["label"] == 1)).sum())
        sr = int(((d["domain"] == "scenes") & (d["label"] == 0)).sum())
        sf = int(((d["domain"] == "scenes") & (d["label"] == 1)).sum())
        mo = len(d) - (fr + ff + sr + sf)
        lines.append(f"| `{sname}` | {len(d):,} | {fr:,} | {ff:,} | {sr:,} | {sf:,} | {mo:,} |")

    # 2. Generator breakdown & <=15% share check
    lines.append("\n## 2. Generator Counts & Share (Trained Pool: `v2_train + v2_val + v2_test`)\n")
    tr_all = pd.concat([splits["v2_train"], splits["v2_val"], splits["v2_test"]], ignore_index=True)
    fakes_only = tr_all[tr_all["label"] == 1]
    tot_fakes = max(1, len(fakes_only))
    lines.append("| Domain | Generator | Train | Val | Test | Total | Share of All Fakes |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for (dom, gen), grp in tr_all.groupby(["domain", "generator"]):
        ntr = int((grp["split"] == "train").sum())
        nva = int((grp["split"] == "val").sum())
        nte = int((grp["split"] == "test").sum())
        ntot = len(grp)
        share = f"{100.0 * ntot / tot_fakes:.1f}%" if grp["label"].iloc[0] == 1 else "Real"
        lines.append(f"| `{dom}` | `{gen}` | {ntr:,} | {nva:,} | {nte:,} | {ntot:,} | {share} |")

    # 3. Raw metadata (format, resolution, JPEG QF) per domain & class AND per source/generator BEFORE preprocessing
    lines.append("\n## 3. Raw File Formats, Sizes & JPEG Quality BEFORE `to_64` Preprocessing\n")
    merged = splits["v2_all"].merge(
        raw_df[["path", "format", "width", "height", "bytes", "jpeg_qf"]],
        on="path",
        how="left",
    )
    lines.append("### 3A. Summary by Domain & Class (`v2_all`)\n")
    lines.append("| Domain | Class | Count | Formats | Median WxH | Min-Max W | JPEG QF Median (p10-p90) |")
    lines.append("|---|---|---:|---|---|---|---|")
    for (dom, lbl), grp in merged[merged["domain"].isin(["faces", "scenes"])].groupby(["domain", "label"]):
        cls_name = "Fake (1)" if lbl == 1 else "Real (0)"
        fmt_str = ", ".join(f"{k}:{v:,}" for k, v in grp["format"].value_counts().items())
        w_med = int(grp["width"].median()) if grp["width"].notna().any() else 0
        h_med = int(grp["height"].median()) if grp["height"].notna().any() else 0
        w_min = int(grp["width"].min()) if grp["width"].notna().any() else 0
        w_max = int(grp["width"].max()) if grp["width"].notna().any() else 0
        qfs = pd.to_numeric(grp["jpeg_qf"], errors="coerce").dropna()
        qf_str = f"{qfs.median():.1f} ({qfs.quantile(0.1):.0f}-{qfs.quantile(0.9):.0f})" if len(qfs) > 0 else "N/A (PNG/no-DQT)"
        lines.append(f"| `{dom}` | {cls_name} | {len(grp):,} | {fmt_str} | {w_med}x{h_med} | {w_min}-{w_max} | {qf_str} |")

    lines.append("\n### 3B. Complete Per-Source & Per-Generator Audit (All Extracted Manifests)\n")
    lines.append("| Domain | Class | Source | Generator | OrigSplit | Count | Formats | Width (min/p50/max) | Height (min/p50/max) | JPEG QF p50 (p10-p90) | Notes / Fixed-Size Check |")
    lines.append("|---|---|---|---|---|---:|---|---|---|---|---|---|")
    for (dom, lbl, src, gen, osp), grp in raw_df.groupby(["domain", "label", "source", "generator", "orig_split"], sort=True):
        cls_name = "Fake" if lbl == 1 else "Real"
        fmt_str = ", ".join(f"{k}:{v:,}" for k, v in grp["format"].value_counts().items())
        w_min, w_med, w_max = int(grp["width"].min()), int(grp["width"].median()), int(grp["width"].max())
        h_min, h_med, h_max = int(grp["height"].min()), int(grp["height"].median()), int(grp["height"].max())
        qfs = pd.to_numeric(grp["jpeg_qf"], errors="coerce").dropna()
        qf_str = f"{qfs.median():.1f} ({qfs.quantile(0.1):.0f}-{qfs.quantile(0.9):.0f})" if len(qfs) > 0 else "N/A"
        n_sub64 = int(((grp["width"] < 64) | (grp["height"] < 64)).sum())
        notes: list[str] = []
        if src in MFM_ONLY_REAL_SOURCES and lbl == 0:
            notes.append("MFM-only real (small/pre-downscaled)")
        elif w_min == w_max and h_min == h_max:
            notes.append(f"fixed {w_med}x{h_med}")
        if n_sub64 > 0:
            notes.append(f"{n_sub64:,} <64px excluded")
        if osp == "unseen":
            notes.append("held-out unseen")
        note_str = "; ".join(notes) if notes else "variable native"
        lines.append(
            f"| `{dom}` | {cls_name} | `{src}` | `{gen}` | `{osp}` | {len(grp):,} | {fmt_str} | "
            f"{w_min}/{w_med}/{w_max} | {h_min}/{h_med}/{h_max} | {qf_str} | {note_str} |"
        )

    # 4. Within-domain pre-to_64 log-FFT shortcut check
    lines.append("\n## 4. Within-Domain Pre-Preprocessing Log-FFT Shortcut Audit (Deterministic 64x64)\n")
    lines.append("> Warning threshold per Section 4.4: > 95% accuracy / AUC on raw real vs fake within one domain.\n")
    for dom, sc in shortcuts.items():
        flag = " **ALERT (>95%)**" if sc.get("acc", 0.0) > 0.95 else ""
        lines.append(
            f"- **{dom}**: n={sc.get('n_total', 0)} (test={sc.get('n_test', 0)}), "
            f"Log-FFT Acc = **{sc.get('acc', 0.0)*100:.2f}%**, AUC = **{sc.get('auc', 0.0):.4f}**{flag}"
        )

    lines.append("\nFigures saved:\n- `results/figures/v2_mean_spectra_domains.png`\n- `results/figures/v2_radial_spectra_profile.png`\n")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Step 2 CSVs, raw audit, and mean spectra plots.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw_v2"))
    parser.add_argument("--csv-dir", type=Path, default=Path("data/csv"))
    parser.add_argument("--realworld-dir", type=Path, default=Path("data/realworld"))
    parser.add_argument("--fig-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--report", type=Path, default=Path("results/data_audit_v2.md"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    raw_df = load_all_raw_manifests(args.raw_root / "_manifests")
    splits = build_splits_and_csvs(raw_df, args.csv_dir, args.realworld_dir, seed=args.seed)

    tr_val_te = pd.concat([splits["v2_train"], splits["v2_val"], splits["v2_test"]], ignore_index=True)
    shortcuts = {
        "faces": run_manual_fft_shortcut_check(splits["v2_train"], raw_df, "faces", seed=args.seed),
        "scenes": run_manual_fft_shortcut_check(splits["v2_train"], raw_df, "scenes", seed=args.seed),
    }
    print("Shortcut results:", shortcuts, flush=True)

    yt_paths = sorted((args.realworld_dir / "youtube").glob("*")) if (args.realworld_dir / "youtube").exists() else []
    yt_paths = [p for p in yt_paths if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    compute_and_plot_mean_spectra(splits["v2_train"], yt_paths, args.fig_dir, seed=args.seed)
    write_audit_report(args.report, raw_df, splits, shortcuts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
