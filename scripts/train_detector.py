"""Stage B2: Train SPAI-style detector head (clean cached/on-the-fly or robust on-the-fly)."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import load_config, seed_everything
from spai_mini.datasets import build_bank_dataloader, build_dataloader
from spai_mini.heads import SPAIDetector, build_spai_detector
from spai_mini.inference import (
    calibrate_and_save_thresholds,
    compute_v2_val_breakdown,
    eval_v2_loader,
)
from spai_mini.metrics import (
    accuracy_score_manual,
    bootstrap_ci,
    compute_binary_metrics,
    find_val_thresholds,
    roc_auc_score_manual,
    upsert_metrics_row,
)
from spai_mini.optim import CosineScheduler, ManualAdamW, ManualSGD, bce_with_logits_manual
from spai_mini.preprocess import apply_bandlimit_batch
from spai_mini.utils import (
    MetricLogger,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    setup_amp,
)


def parse_args(argv: list[str] | None = None) -> tuple[Any, argparse.Namespace]:
    p = argparse.ArgumentParser(description="Stage B2: Train SPAI-style spectral detector")
    p.add_argument("--config", type=Path, default=None, help="Path to YAML configuration file.")
    p.add_argument("--override", nargs="*", default=[], help="Optional key=val config overrides.")
    p.add_argument("--v2", action="store_true", help="Train on v2 64x64 crop bank with balanced sampler.")
    p.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional full detector checkpoint to initialize weights before stage-2 fine-tuning.",
    )
    args = p.parse_args(argv)
    return load_config(args.config, overrides=args.override), args


def _resolve_cache_dir(cfg) -> Path:
    if cfg.train.random_backbone:
        tag = f"random_seed{cfg.project.seed}_r{cfg.model.r0:g}"
    else:
        tag = f"{Path(cfg.train.backbone_checkpoint).stem}_r{cfg.model.r0:g}"
    return Path(cfg.data.processed_dir) / "feature_cache" / tag


def _build_optimizer(model: SPAIDetector, cfg) -> ManualAdamW | ManualSGD:
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]

    if backbone_params:
        param_groups = [
            {"params": head_params, "lr": cfg.train.lr, "weight_decay": cfg.train.weight_decay},
            {
                "params": backbone_params,
                "lr": cfg.train.finetune_lr,
                "weight_decay": cfg.train.weight_decay,
            },
        ]
    else:
        param_groups = [{"params": head_params, "lr": cfg.train.lr, "weight_decay": cfg.train.weight_decay}]

    if cfg.train.optimizer.lower() == "sgd":
        return ManualSGD(param_groups, lr=cfg.train.lr, momentum=cfg.train.momentum)
    return ManualAdamW(param_groups, lr=cfg.train.lr)


@torch.no_grad()
def _eval_detector(
    model: SPAIDetector,
    loader: DataLoader,
    device: torch.device,
    amp_ctx_factory,
    cached: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probs_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    loss_sum = 0.0
    total_n = 0

    for batch in loader:
        if cached:
            s, f_last, y = batch
            s = s.to(device, non_blocking=True)
            f_last = f_last.to(device, non_blocking=True)
            y_f = y.to(device, non_blocking=True, dtype=torch.float32)
            with amp_ctx_factory():
                logits = model.head(s, f_last)
                loss = bce_with_logits_manual(logits, y_f)
        else:
            x, y = batch
            x = x.to(device, non_blocking=True)
            y_f = y.to(device, non_blocking=True, dtype=torch.float32)
            with amp_ctx_factory():
                logits = model(x)
                loss = bce_with_logits_manual(logits, y_f)

        probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels_list.append(y.numpy())
        loss_sum += float(loss.item()) * y.shape[0]
        total_n += y.shape[0]

    return np.concatenate(labels_list), np.concatenate(probs_list), loss_sum / max(1, total_n)


def _run_v2(cfg: Any, init_from: Path | None = None) -> None:
    seed_everything(cfg.project.seed)
    device = resolve_device(cfg.project.device)
    amp_ctx_factory, scaler = setup_amp(device, cfg.project.amp_dtype)

    model = build_spai_detector(cfg, load_backbone_weights=(init_from is None)).to(device)
    if init_from is not None:
        load_checkpoint(init_from, model, map_location=device, strict=True)
        model._apply_freeze_policy()
        print(f"  Initialized detector from {init_from}", flush=True)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_trainable = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    print(
        f"[{cfg.project.experiment_name} v2] sim_mode={cfg.model.sim_mode} | r0={cfg.model.r0} | "
        f"ctx_drop={cfg.model.context_dropout} | bandlimit_p={cfg.aug.bandlimit_p} | "
        f"ft_blocks={model.finetune_blocks} | trainable={trainable_params:,} (backbone={backbone_trainable:,})",
        flush=True,
    )

    train_loader, train_ds = build_bank_dataloader(
        cfg, split="train", batch_size=cfg.train.batch_size, train=True, balanced=True, bandlimit_in_dataset=False
    )
    val_loader, val_ds = build_bank_dataloader(
        cfg, split="val", batch_size=cfg.train.batch_size, train=False, balanced=False
    )
    test_loader, test_ds = build_bank_dataloader(
        cfg, split="test", batch_size=cfg.train.batch_size, train=False, balanced=False
    )

    optimizer = _build_optimizer(model, cfg)
    scheduler = CosineScheduler(optimizer, t_max=cfg.train.epochs, eta_min=cfg.train.min_lr)

    exp_name = cfg.project.experiment_name
    hist_csv = Path(cfg.project.runs_dir) / exp_name / "history.csv"
    if hist_csv.exists():
        hist_csv.unlink()
    logger = MetricLogger(Path(cfg.project.runs_dir) / exp_name)
    weights_dir = Path(cfg.project.weights_dir)
    best_ckpt = weights_dir / f"{exp_name}_best.pt"
    last_ckpt = weights_dir / f"{exp_name}_last.pt"

    accum_steps = max(1, int(getattr(cfg.train, "grad_accum_steps", 1)))
    best_worst_auc = -math.inf
    patience_left = cfg.train.early_stopping_patience

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        pbar = tqdm(enumerate(train_loader), total=n_batches, desc=f"v2 Epoch {epoch}/{cfg.train.epochs}", leave=False)

        for step_idx, (x, y, _dom_id, _gen_id) in pbar:
            x = x.to(device, non_blocking=True)
            y_f = y.to(device, non_blocking=True, dtype=torch.float32)

            # Band-limit augmentation inside training loop ONLY (not inside extract_spectral_features)
            if cfg.aug.bandlimit_p > 0.0:
                x = apply_bandlimit_batch(
                    x,
                    p=cfg.aug.bandlimit_p,
                    r_min=cfg.aug.bandlimit_r_range[0],
                    r_max=cfg.aug.bandlimit_r_range[1],
                )

            with amp_ctx_factory():
                logits = model(x)
                loss = bce_with_logits_manual(logits, y_f)

            # Handle last partial accumulation window properly
            rem_start = (n_batches // accum_steps) * accum_steps
            win_div = (n_batches - rem_start) if step_idx >= rem_start else accum_steps
            loss_scaled = loss / float(max(1, win_div))
            if scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            if ((step_idx + 1) % accum_steps == 0) or ((step_idx + 1) == n_batches):
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            bs = y.shape[0]
            train_loss_sum += float(loss.item()) * bs
            train_n += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        lr_now = float(optimizer.param_groups[0]["lr"])
        lr_encoder = float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups)>1 else 0.0
        scheduler.step()
        train_loss = train_loss_sum / max(1, train_n)

        y_val, p_val, dom_val, gen_val, val_loss = eval_v2_loader(model, val_loader, device, amp_ctx_factory)
        brk = compute_v2_val_breakdown(
            y_val, p_val, dom_val, gen_val, val_ds.id_to_domain, val_ds.id_to_generator
        )
        worst_auc = brk["worst_domain_auc"]
        val_acc = accuracy_score_manual(y_val, (p_val >= 0.5).astype(np.int64))

        log_row: dict[str, float] = {
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auc": brk["overall_auc"],
            "worst_dom_auc": worst_auc,
            "val_acc": val_acc,
            "lr": lr_now, "lr_encoder": lr_encoder,
        }
        for dk, dv in brk["domain_auc"].items():
            log_row[f"val_auc_{dk}"] = dv
        for dk, pv in brk["real_mean_p"].items():
            log_row[f"val_real_p_{dk}"] = pv
        for gk, gv in brk["generator_auc"].items():
            log_row[f"val_auc_{gk}"] = gv
        logger.log(epoch, log_row)

        dom_str = ", ".join(f"{k}:{v:.4f}" for k, v in sorted(brk["domain_auc"].items()))
        realp_str = ", ".join(f"{k}:{v:.3f}" for k, v in sorted(brk["real_mean_p"].items()))
        gen_str = ", ".join(f"{k}:{v:.3f}" for k, v in sorted(brk["generator_auc"].items()))
        print(
            f"Epoch {epoch:02d}/{cfg.train.epochs} | tr_loss={train_loss:.4f} | va_loss={val_loss:.4f} | "
            f"worst_auc={worst_auc:.4f} ({dom_str}) | real_p=({realp_str})\n"
            f"  gen_auc: {gen_str}",
            flush=True,
        )

        save_checkpoint(last_ckpt, model, optimizer, epoch=epoch, best_metric=max(worst_auc, best_worst_auc))
        if worst_auc > best_worst_auc:
            best_worst_auc = worst_auc
            patience_left = cfg.train.early_stopping_patience
            save_checkpoint(best_ckpt, model, optimizer, epoch=epoch, best_metric=max(worst_auc, best_worst_auc))
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping at epoch {epoch} (best worst_dom_auc={best_worst_auc:.4f})", flush=True)
                break

    logger.close()

    load_checkpoint(best_ckpt, model, map_location=device)
    y_val, p_val, dom_val, gen_val, _ = eval_v2_loader(model, val_loader, device, amp_ctx_factory)
    tuned_thr, fpr5_thr = find_val_thresholds(y_val, p_val, fpr_target=0.05)

    thr_path = weights_dir / f"{exp_name}_thresholds.json"
    thr_info = calibrate_and_save_thresholds(
        model,
        y_val,
        p_val,
        dom_val,
        val_ds.id_to_domain,
        cfg,
        device,
        amp_ctx_factory,
        out_path=thr_path,
        root_dir=ROOT,
    )

    y_test, p_test, dom_te, gen_te, _ = eval_v2_loader(model, test_loader, device, amp_ctx_factory)
    te_brk = compute_v2_val_breakdown(
        y_test, p_test, dom_te, gen_te, test_ds.id_to_domain, test_ds.id_to_generator
    )
    metrics = compute_binary_metrics(y_test, p_test, tuned_threshold=tuned_thr, fpr5_threshold=fpr5_thr)
    _, auc_lo, auc_hi = bootstrap_ci(y_test, p_test, roc_auc_score_manual, n_boot=1000, seed=cfg.project.seed)
    _, acc_lo, acc_hi = bootstrap_ci(
        y_test,
        p_test,
        lambda yt, yp: accuracy_score_manual(yt, (yp >= 0.5).astype(np.int64)),
        n_boot=1000,
        seed=cfg.project.seed,
    )

    row = {
        "model": exp_name,
        "test_set": "v2_test_crops",
        **metrics,
        "auc_ci_low": auc_lo,
        "auc_ci_high": auc_hi,
        "acc_05_ci_low": acc_lo,
        "acc_05_ci_high": acc_hi,
    }
    metrics_csv = Path(cfg.project.results_dir) / "metrics.csv"
    upsert_metrics_row(metrics_csv, row)

    pred_dir = Path(cfg.project.results_dir) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        pred_dir / f"{exp_name}_v2_test_crops.npz",
        y_true=y_test,
        y_prob=p_test,
        domain_ids=dom_te,
        generator_ids=gen_te,
        tuned_threshold=np.array([tuned_thr]),
        fpr5_threshold=np.array([fpr5_thr]),
    )

    print(
        f"\n[{exp_name}] v2_test Results:\n"
        f"  Best Worst-Dom Val AUC: {best_worst_auc:.4f}\n"
        f"  ROC-AUC : {metrics['roc_auc']:.4f} (95% CI [{auc_lo:.4f}, {auc_hi:.4f}]) | dom={te_brk['domain_auc']}\n"
        f"  AP      : {metrics['ap']:.4f}\n"
        f"  Acc@0.5 : {metrics['acc_05']:.4f} | TPR@5%={metrics['tpr_at_fpr5']:.4f} (actual FPR={metrics['actual_fpr']:.4f})\n"
        f"  Thresholds saved -> {thr_path} (val_fpr5={thr_info['val_fpr5_threshold']:.4f}, "
        f"calib_rec={thr_info['recommended_fpr5_threshold']:.4f})\n"
        f"  Test gens: { {k: round(v, 4) for k, v in sorted(te_brk['generator_auc'].items())} }",
        flush=True,
    )


def main() -> None:
    cfg, cli_args = parse_args()
    if not cli_args.v2 and Path("verified/v1/train.csv").exists() and cfg.data.csv_dir=="data/csv":
        cfg.data.csv_dir="verified/v1"
    if cli_args.v2 != (cfg.data.image_size==64):
        raise ValueError("Use --v2 together with a 64px config, or select a 32px legacy config")
    if getattr(cli_args, "v2", False):
        _run_v2(cfg, init_from=getattr(cli_args, "init_from", None))
        return
    seed_everything(cfg.project.seed)

    device = resolve_device(cfg.project.device)
    amp_ctx_factory, scaler = setup_amp(device, cfg.project.amp_dtype)

    model = build_spai_detector(cfg, load_backbone_weights=True).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_trainable = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    print(
        f"[{cfg.project.experiment_name}] variant={cfg.train.variant} | r0={cfg.model.r0} | "
        f"trainable={trainable_params:,} (backbone={backbone_trainable:,}) | opt={cfg.train.optimizer}"
    )

    cache_dir = _resolve_cache_dir(cfg)
    can_use_cache = (
        cfg.train.variant == "clean"
        and not cfg.train.partial_finetune
        and (cache_dir / "train.pt").exists()
        and (cache_dir / "val.pt").exists()
        and (cache_dir / "test.pt").exists()
    )

    csv_dir = Path(cfg.data.csv_dir)
    if can_use_cache:
        from spai_mini.provenance import feature_key
        key=feature_key(ROOT,cfg)
        can_use_cache=all(torch.load(cache_dir/(split+".pt"),map_location="cpu",weights_only=True).get("cache_key")==key
                          for split in ("train","val","test"))
    if can_use_cache:
        print(f"Using cached spectral features from {cache_dir}")
        tr_d = torch.load(cache_dir / "train.pt", map_location="cpu", weights_only=True)
        va_d = torch.load(cache_dir / "val.pt", map_location="cpu", weights_only=True)
        te_d = torch.load(cache_dir / "test.pt", map_location="cpu", weights_only=True)
        train_loader = DataLoader(
            TensorDataset(tr_d["s"], tr_d["f_last"], tr_d["y"]),
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=0,
        )
        val_loader = DataLoader(
            TensorDataset(va_d["s"], va_d["f_last"], va_d["y"]),
            batch_size=cfg.train.batch_size,
            shuffle=False,
            num_workers=0,
        )
        test_loader = DataLoader(
            TensorDataset(te_d["s"], te_d["f_last"], te_d["y"]),
            batch_size=cfg.train.batch_size,
            shuffle=False,
            num_workers=0,
        )
    else:
        train_mode = "robust" if cfg.train.variant == "robust" else "clean"
        train_loader = build_dataloader(
            csv_dir / "train.csv", cfg, mode=train_mode, batch_size=cfg.train.batch_size, shuffle=True
        )
        val_loader = build_dataloader(
            csv_dir / "val.csv", cfg, mode="eval", batch_size=cfg.train.batch_size, shuffle=False
        )
        test_loader = build_dataloader(
            csv_dir / "test.csv", cfg, mode="eval", batch_size=cfg.train.batch_size, shuffle=False
        )

    optimizer = _build_optimizer(model, cfg)
    scheduler = CosineScheduler(optimizer, t_max=cfg.train.epochs, eta_min=cfg.train.min_lr)

    exp_name = cfg.project.experiment_name
    logger = MetricLogger(Path(cfg.project.runs_dir) / exp_name)
    weights_dir = Path(cfg.project.weights_dir)
    best_ckpt = weights_dir / f"{exp_name}_best.pt"
    last_ckpt = weights_dir / f"{exp_name}_last.pt"

    best_auc = -math.inf
    patience_left = cfg.train.early_stopping_patience

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.train.epochs}", leave=False)
        for batch in pbar:
            optimizer.zero_grad(set_to_none=True)
            if can_use_cache:
                s, f_last, y = batch
                s = s.to(device, non_blocking=True)
                f_last = f_last.to(device, non_blocking=True)
                y_f = y.to(device, non_blocking=True, dtype=torch.float32)
                with amp_ctx_factory():
                    logits = model.head(s, f_last)
                    loss = bce_with_logits_manual(logits, y_f)
            else:
                x, y = batch
                x = x.to(device, non_blocking=True)
                y_f = y.to(device, non_blocking=True, dtype=torch.float32)
                with amp_ctx_factory():
                    logits = model(x)
                    loss = bce_with_logits_manual(logits, y_f)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            bs = y.shape[0]
            train_loss_sum += float(loss.item()) * bs
            train_n += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        lr_now = float(optimizer.param_groups[0]["lr"])
        lr_encoder = float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups)>1 else 0.0
        scheduler.step()
        train_loss = train_loss_sum / max(1, train_n)

        y_val, p_val, val_loss = _eval_detector(model, val_loader, device, amp_ctx_factory, cached=can_use_cache)
        val_auc = roc_auc_score_manual(y_val, p_val)
        val_acc = accuracy_score_manual(y_val, (p_val >= 0.5).astype(np.int64))

        logger.log(
            epoch,
            {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auc": val_auc,
                "val_acc": val_acc,
                "lr": lr_now, "lr_encoder": lr_encoder,
            },
        )
        print(
            f"Epoch {epoch:02d}/{cfg.train.epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_auc={val_auc:.4f} | val_acc={val_acc:.4f}"
        )

        save_checkpoint(last_ckpt, model, optimizer, epoch=epoch, best_metric=max(val_auc, best_auc))
        if val_auc > best_auc:
            best_auc = val_auc
            patience_left = cfg.train.early_stopping_patience
            save_checkpoint(best_ckpt, model, optimizer, epoch=epoch, best_metric=max(val_auc, best_auc))
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping at epoch {epoch} (best val_auc={best_auc:.4f})")
                break

    logger.close()

    load_checkpoint(best_ckpt, model, map_location=device)
    y_val, p_val, _ = _eval_detector(model, val_loader, device, amp_ctx_factory, cached=can_use_cache)
    tuned_thr, fpr5_thr = find_val_thresholds(y_val, p_val, fpr_target=0.05)

    y_test, p_test, _ = _eval_detector(model, test_loader, device, amp_ctx_factory, cached=can_use_cache)
    metrics = compute_binary_metrics(y_test, p_test, tuned_threshold=tuned_thr, fpr5_threshold=fpr5_thr)
    _, auc_lo, auc_hi = bootstrap_ci(y_test, p_test, roc_auc_score_manual, n_boot=1000, seed=cfg.project.seed)
    _, acc_lo, acc_hi = bootstrap_ci(
        y_test,
        p_test,
        lambda yt, yp: accuracy_score_manual(yt, (yp >= 0.5).astype(np.int64)),
        n_boot=1000,
        seed=cfg.project.seed,
    )

    row = {
        "model": exp_name,
        "test_set": "clean",
        **metrics,
        "auc_ci_low": auc_lo,
        "auc_ci_high": auc_hi,
        "acc_05_ci_low": acc_lo,
        "acc_05_ci_high": acc_hi,
    }
    metrics_csv = Path(cfg.project.results_dir) / "metrics.csv"
    upsert_metrics_row(metrics_csv, row)

    pred_dir = Path(cfg.project.results_dir) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        pred_dir / f"{exp_name}_clean.npz",
        y_true=y_test,
        y_prob=p_test,
        tuned_threshold=np.array([tuned_thr]),
        fpr5_threshold=np.array([fpr5_thr]),
    )

    print(
        f"\n[{exp_name}] Clean Test Results:\n"
        f"  Val AUC : {best_auc:.4f}\n"
        f"  ROC-AUC : {metrics['roc_auc']:.4f} (95% CI [{auc_lo:.4f}, {auc_hi:.4f}])\n"
        f"  AP      : {metrics['ap']:.4f}\n"
        f"  Acc@0.5 : {metrics['acc_05']:.4f} (95% CI [{acc_lo:.4f}, {acc_hi:.4f}])\n"
        f"  Acc@val : {metrics['acc_tuned']:.4f} (thr={tuned_thr:.4f}, F1={metrics['f1_tuned']:.4f})\n"
        f"  TPR@5%  : {metrics['tpr_at_fpr5']:.4f} (actual FPR={metrics['actual_fpr']:.4f})\n"
        f"Saved row to {metrics_csv}"
    )


if __name__ == "__main__":
    main()
