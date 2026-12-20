"""Shared v2 inference, logit aggregation, domain/generator breakdown, and threshold calibration."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from spai_mini.config import Config
from spai_mini.metrics import find_val_thresholds, roc_auc_score_manual
from spai_mini.optim import bce_with_logits_manual
from spai_mini.preprocess import native_crops, resize_whole, to_tensor64


def uncertainty_band(cfg: Config, threshold: float) -> tuple[float, float]:
    """Use the active threshold for margin-based models, preserving legacy bands."""
    margin = cfg.infer.uncertainty_margin
    if margin is None:
        return cfg.infer.uncertain_low, cfg.infer.uncertain_high
    if not 0 < margin < 1:
        raise ValueError("uncertainty_margin must be between zero and one")
    return max(0.0, threshold - margin), min(1.0, threshold + margin)


def aggregate_logits_batch(logits: torch.Tensor, mode: str = "trimmed_mean", trim_frac: float = 0.1) -> torch.Tensor:
    """Vectorized version of `aggregate_logits` for shape `(B, K)` returning `(B,)`."""
    if logits.ndim == 1:
        return aggregate_logits(logits, mode=mode, trim_frac=trim_frac).unsqueeze(0)
    vals = logits.detach().float()
    b, k_total = vals.shape
    if k_total == 0:
        raise ValueError("Cannot aggregate empty logits tensor.")
    if mode == "mean" or k_total <= 2:
        return vals.mean(dim=1)
    if mode == "median":
        return vals.median(dim=1).values
    if mode == "trimmed_mean":
        k = int(k_total * float(trim_frac))
        if k <= 0 or (k_total - 2 * k) < 1:
            return vals.mean(dim=1)
        sorted_vals, _ = torch.sort(vals, dim=1)
        return sorted_vals[:, k : k_total - k].mean(dim=1)
    raise ValueError(f"Unsupported logit aggregation mode: '{mode}'")


def aggregate_logits(logits: torch.Tensor, mode: str = "trimmed_mean", trim_frac: float = 0.1) -> torch.Tensor:
    """Aggregate per-crop logits `(K,)` into a single scalar logit.

    `trimmed_mean` drops `floor(K * trim_frac)` lowest and highest crop logits
    before averaging (when `K - 2*k >= 1`), preventing one outlier corner/text box
    from dominating the image score.
    """
    vals = logits.detach().float().reshape(-1)
    if vals.numel() == 0:
        raise ValueError("Cannot aggregate empty logits tensor.")
    if mode == "mean" or vals.numel() <= 2:
        return vals.mean()
    if mode == "median":
        return vals.median()
    if mode == "trimmed_mean":
        k = int(vals.numel() * float(trim_frac))
        if k <= 0 or (vals.numel() - 2 * k) < 1:
            return vals.mean()
        sorted_vals, _ = torch.sort(vals)
        return sorted_vals[k : vals.numel() - k].mean()
    raise ValueError(f"Unsupported logit aggregation mode: '{mode}'")


def prepare_crops(img, cfg, seed=None):
    """Return the same crop coordinates for an upload and a batch evaluation."""
    size=int(cfg.data.image_size)
    rng=random.Random(cfg.project.seed if seed is None else seed)
    if cfg.data.crop_mode == "resize":
        w,h=img.size
        side=min(w,h)
        x,y=(w-side)//2,(h-side)//2
        return [resize_whole(img,size=size,rng=rng,train=False)], [(x,y,x+side,y+side)]
    crops, boxes=native_crops(img,n=cfg.infer.n_crops,size=size,rng=rng,mode="texture",return_boxes=True)
    distinct=dict(zip(boxes,crops))
    return list(distinct.values()), list(distinct)


@torch.no_grad()
def predict_image_multicrop(
    model: torch.nn.Module,
    img: Image.Image,
    cfg: Config,
    device: torch.device,
    amp_ctx_factory: Any,
    seed: int | None = None,
    apply_transform: Any | None = None,
) -> dict[str, Any]:
    """Run deterministic multi-crop (or deterministic whole-resize) inference on a single PIL image.

    Applies NO re-encoding at inference. Draws `n_crops` texture-selected native 64x64 crops
    (or 1 center-cropped BICUBIC image when `cfg.data.crop_mode == 'resize'`), runs a single batched
    forward pass, and averages crop logits with `cfg.infer.agg`.
    """
    model.eval()
    size = int(cfg.data.image_size)
    orig_w, orig_h = img.size
    agg_mode = cfg.infer.agg
    crops_pil, boxes = prepare_crops(img, cfg, seed)
    batch = torch.stack([to_tensor64(c, size=size) for c in crops_pil], dim=0).to(device)
    if apply_transform is not None:
        batch = apply_transform(batch)

    with amp_ctx_factory():
        if hasattr(model,"image_scores"):
            agg_logit,crop_logits,_ = model.image_scores(batch)
        else:
            crop_logits = model(batch).float().reshape(-1)
            agg_logit = aggregate_logits(crop_logits,mode=agg_mode)
    prob = float(torch.sigmoid(agg_logit).item())
    crop_probs = torch.sigmoid(crop_logits).cpu().numpy().tolist()

    return {
        "prob": prob,
        "logit": float(agg_logit.item()),
        "crop_logits": crop_logits.cpu().numpy().tolist(),
        "crop_probs": crop_probs,
        "boxes": boxes,
        "orig_w": orig_w,
        "orig_h": orig_h,
    }


def compute_v2_val_breakdown(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    domain_ids: np.ndarray,
    generator_ids: np.ndarray,
    id_to_domain: dict[int, str],
    id_to_generator: dict[int, str],
) -> dict[str, Any]:
    """Compute overall, per-domain, worst-domain, and per-generator validation AUCs + real P(fake) means."""
    overall_auc = float(roc_auc_score_manual(y_true, y_prob))
    domain_auc: dict[str, float] = {}
    real_mean_p: dict[str, float] = {}
    generator_auc: dict[str, float] = {}

    for d_id, dom_name in sorted(id_to_domain.items()):
        mask = domain_ids == d_id
        if not np.any(mask):
            continue
        dy = y_true[mask]
        dp = y_prob[mask]
        reals_m = dy == 0
        if np.any(reals_m):
            real_mean_p[dom_name] = float(np.mean(dp[reals_m]))
        if np.any(dy == 0) and np.any(dy == 1):
            domain_auc[dom_name] = float(roc_auc_score_manual(dy, dp))

        # Per-generator AUC against that domain's real negatives
        real_idx = np.flatnonzero(mask & (y_true == 0))
        if len(real_idx) > 0:
            for g_id, gen_name in sorted(id_to_generator.items()):
                fake_idx = np.flatnonzero(mask & (y_true == 1) & (generator_ids == g_id))
                if len(fake_idx) > 0:
                    comb = np.concatenate([real_idx, fake_idx])
                    generator_auc[gen_name] = float(roc_auc_score_manual(y_true[comb], y_prob[comb]))

    worst_dom_auc = min(domain_auc.values()) if domain_auc else overall_auc
    return {
        "overall_auc": overall_auc,
        "worst_domain_auc": float(worst_dom_auc),
        "domain_auc": domain_auc,
        "real_mean_p": real_mean_p,
        "generator_auc": generator_auc,
    }


def _score_csv_paths(
    model: torch.nn.Module,
    csv_path: Path,
    root_dir: Path,
    cfg: Config,
    device: torch.device,
    amp_ctx_factory: Any,
) -> tuple[np.ndarray, np.ndarray]:
    if not csv_path.exists():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    ys: list[int] = []
    ps: list[float] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            rel = Path(row["path"])
            p = rel if rel.is_absolute() else root_dir / rel
            if not p.exists():
                raise FileNotFoundError(p)
            with Image.open(p) as im:
                res = predict_image_multicrop(
                    model, im, cfg, device, amp_ctx_factory, seed=cfg.project.seed
                )
            ys.append(int(row["label"]))
            ps.append(float(res["prob"]))
    return np.asarray(ys, dtype=np.int64), np.asarray(ps, dtype=np.float64)


def calibrate_and_save_thresholds(
    model: torch.nn.Module,
    y_val: np.ndarray,
    p_val: np.ndarray,
    val_domain_ids: np.ndarray,
    id_to_domain: dict[int, str],
    cfg: Config,
    device: torch.device,
    amp_ctx_factory: Any,
    out_path: Path,
    root_dir: Path,
) -> dict[str, Any]:
    """Compute & save validation 5%-FPR and realworld-calibration thresholds JSON."""
    tuned_thr, val_fpr5_thr = find_val_thresholds(y_val, p_val, fpr_target=0.05)

    val_domain_fprs: dict[str, float] = {}
    for d_id, dom_name in sorted(id_to_domain.items()):
        m = (val_domain_ids == d_id) & (y_val == 0)
        if np.any(m):
            val_domain_fprs[dom_name] = float(np.mean(p_val[m] >= val_fpr5_thr))

    rw_calib_csv = root_dir / cfg.data.csv_dir / "realworld_calib.csv"
    v2_calib_csv = root_dir / cfg.data.csv_dir / "v2_calib.csv"
    y_rw, p_rw = _score_csv_paths(model, rw_calib_csv, root_dir, cfg, device, amp_ctx_factory)
    y_v2c, p_v2c = _score_csv_paths(model, v2_calib_csv, root_dir, cfg, device, amp_ctx_factory)

    rw_reals = p_rw[y_rw == 0] if len(y_rw) > 0 else np.empty(0, dtype=np.float64)
    if len(rw_reals) > 0:
        _, rw_fpr5 = find_val_thresholds(y_rw, p_rw, fpr_target=0.05)
    else:
        rw_fpr5 = val_fpr5_thr

    comb_y = np.concatenate([y_rw, y_v2c]) if (len(y_rw) + len(y_v2c)) > 0 else np.empty(0, dtype=np.int64)
    comb_p = np.concatenate([p_rw, p_v2c]) if (len(p_rw) + len(p_v2c)) > 0 else np.empty(0, dtype=np.float64)
    comb_reals_cnt = int(np.sum(comb_y == 0)) if len(comb_y) > 0 else 0
    if comb_reals_cnt >= 10:
        _, comb_fpr5 = find_val_thresholds(comb_y, comb_p, fpr_target=0.05)
    else:
        comb_fpr5 = val_fpr5_thr

    # Prefer true realworld_calib when >= 10 reals are present; otherwise fall back cleanly to combined/val threshold
    recommended_thr = float(rw_fpr5) if len(rw_reals) >= 10 else float(comb_fpr5)

    low, high = uncertainty_band(cfg, recommended_thr)
    payload: dict[str, Any] = {
        "experiment": cfg.project.experiment_name,
        "val_best_f1_threshold": float(tuned_thr),
        "val_fpr5_threshold": float(val_fpr5_thr),
        "val_domain_fprs_at_val_fpr5": val_domain_fprs,
        "realworld_calib_n_total": int(len(y_rw)),
        "realworld_calib_n_real": int(len(rw_reals)),
        "realworld_calib_fpr5_threshold": float(rw_fpr5),
        "v2_calib_n_total": int(len(y_v2c)),
        "v2_calib_n_real": int(np.sum(y_v2c == 0)) if len(y_v2c) > 0 else 0,
        "combined_calib_fpr5_threshold": float(comb_fpr5),
        "recommended_fpr5_threshold": recommended_thr,
        "uncertain_low": low,
        "uncertain_high": high,
        "crop_mode": str(cfg.data.crop_mode),
        "n_crops": int(cfg.infer.n_crops),
        "agg": str(cfg.infer.agg),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


@torch.no_grad()
def eval_v2_loader(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    amp_ctx_factory: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate any model returning (B,) logits over a 4-tuple BankDataset DataLoader."""
    model.eval()
    ys, ps, doms, gens = [], [], [], []
    loss_sum = 0.0
    total_n = 0

    for x, y, dom_id, gen_id in loader:
        x = x.to(device, non_blocking=True)
        y_f = y.to(device, non_blocking=True, dtype=torch.float32)
        with amp_ctx_factory():
            logits = model(x)
            loss = bce_with_logits_manual(logits, y_f)
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
        doms.append(dom_id.numpy())
        gens.append(gen_id.numpy())
        loss_sum += float(loss.item()) * x.shape[0]
        total_n += x.shape[0]

    return (
        np.concatenate(ys),
        np.concatenate(ps),
        np.concatenate(doms),
        np.concatenate(gens),
        loss_sum / max(1, total_n),
    )
