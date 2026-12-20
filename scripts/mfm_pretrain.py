"""Stage B1: Self-supervised Masked Frequency Modeling (MFM) pretraining on real images."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import load_config, seed_everything
from spai_mini.datasets import ImageCSVDataset, build_dataloader
from spai_mini.fft_utils import log_magnitude_spectrum
from spai_mini.mfm import build_mfm_model, mfm_frequency_loss, sample_frequency_masks
from spai_mini.optim import ManualAdamW, WarmupCosineScheduler
from spai_mini.preprocess import native_crops, reencode_stage
from spai_mini.utils import MetricLogger, load_checkpoint, resolve_device, save_checkpoint, setup_amp


def _read_one_real(args: tuple[dict[str, str], Path, int]) -> torch.Tensor:
    from torchvision.transforms import functional as TF

    row, root_dir, image_size = args
    if int(row["label"]) != 0:
        raise ValueError("Anti-leakage violation: non-real sample in MFM CSV")
    with Image.open(root_dir / row["path"]) as im:
        rgb = im.convert("RGB")
        if rgb.size != (image_size, image_size):
            rgb = rgb.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
        return TF.pil_to_tensor(rgb)


def _load_cached_reals_tensor(csv_path: Path, root_dir: Path, image_size: int, workers: int = 8) -> torch.Tensor:
    """Load all real images into a single uint8 tensor (N, 3, H, W) in RAM (~138 MB for 45k)."""
    import csv

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    tasks = [(row, root_dir, image_size) for row in rows]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tensors = list(tqdm(pool.map(_read_one_real, tasks), total=len(tasks), desc="Caching real images to RAM"))
    return torch.stack(tensors, dim=0)


def _augment_batch_tensor(
    x_u8: torch.Tensor,
    scale: tuple[float, float] = (0.6, 1.0),
    ratio: tuple[float, float] = (0.75, 1.3333),
) -> torch.Tensor:
    """Vectorized GPU RandomResizedCrop + horizontal flip on a uint8 batch (B, C, H, W)."""
    b, _, h, w = x_u8.shape
    device = x_u8.device
    x = x_u8.float() / 255.0

    # Sample crop scale & aspect ratio per sample (standard RandomResizedCrop distribution)
    s = torch.empty(b, device=device).uniform_(scale[0], scale[1])
    log_r = torch.empty(b, device=device).uniform_(math.log(ratio[0]), math.log(ratio[1]))
    r = torch.exp(log_r)
    ch = torch.clamp(torch.sqrt(s / r), max=1.0)
    cw = torch.clamp(torch.sqrt(s * r), max=1.0)

    # Random normalized center offset so crop stays inside [-1, 1]
    max_dy = 1.0 - ch
    max_dx = 1.0 - cw
    cy = (torch.rand(b, device=device) * 2.0 - 1.0) * max_dy
    cx = (torch.rand(b, device=device) * 2.0 - 1.0) * max_dx

    # Random horizontal flip sign per sample
    flip_sign = torch.where(torch.rand(b, device=device) < 0.5, -1.0, 1.0)

    theta = torch.zeros(b, 2, 3, device=device, dtype=torch.float32)
    theta[:, 0, 0] = cw * flip_sign
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = ch
    theta[:, 1, 2] = cy

    grid = F.affine_grid(theta, size=list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


@torch.no_grad()
def save_reconstruction_figure(
    model: torch.nn.Module,
    sample_x: torch.Tensor,
    out_path: Path,
    epoch: int,
    r_min: float,
    r_max: float,
) -> None:
    """Save a figure comparing Original / Corrupted / Reconstructed images and their spectra."""
    model.eval()
    n = min(4, sample_x.shape[0])
    x = sample_x[:n]
    mask = sample_frequency_masks(n, x.shape[-2], x.shape[-1], r_min=r_min, r_max=r_max, device=x.device)
    x_hat, x_c, _ = model(x, mask=mask)

    x_cpu = x.detach().float().cpu()
    xc_cpu = x_c.detach().float().cpu()
    xh_cpu = x_hat.detach().float().cpu()

    fig, axes = plt.subplots(n, 6, figsize=(15, 2.6 * n))
    if n == 1:
        axes = axes[None, :]

    col_titles = [
        "Original",
        "Corrupted (input)",
        "Reconstructed",
        "Log-FFT (Orig)",
        "Log-FFT (Corr)",
        "Log-FFT (Recon)",
    ]
    for i in range(n):
        spec_orig = log_magnitude_spectrum(x_cpu[i]).mean(dim=0).numpy()
        spec_corr = log_magnitude_spectrum(xc_cpu[i]).mean(dim=0).numpy()
        spec_recon = log_magnitude_spectrum(xh_cpu[i]).mean(dim=0).numpy()

        panels = [
            (x_cpu[i].clamp(0, 1).permute(1, 2, 0).numpy(), None),
            (xc_cpu[i].clamp(0, 1).permute(1, 2, 0).numpy(), None),
            (xh_cpu[i].clamp(0, 1).permute(1, 2, 0).numpy(), None),
            (spec_orig, "viridis"),
            (spec_corr, "viridis"),
            (spec_recon, "viridis"),
        ]
        for j, (data, cmap) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(data, cmap=cmap)
            if i == 0:
                ax.set_title(col_titles[j], fontsize=9)
            ax.axis("off")

    fig.suptitle(f"MFM Reconstruction Check — Epoch {epoch}", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def verify_reals_train_only(df: pd.DataFrame, split_col: str = "split", name: str = "bank") -> None:
    """Enforce strict anti-leakage guard: refuse any fake (label != 0) or non-train split."""
    if len(df) == 0:
        raise ValueError(f"Empty MFM source '{name}'.")
    bad_labels = df[df["label"].astype(int) != 0]
    if len(bad_labels) > 0:
        raise ValueError(
            f"Anti-leakage violation in '{name}': found {len(bad_labels)} non-real row(s) (label != 0)."
        )
    if split_col in df.columns:
        bad_splits = df[df[split_col].astype(str) != "train"]
        if len(bad_splits) > 0:
            found = sorted(bad_splits[split_col].astype(str).unique().tolist())
            raise ValueError(
                f"Anti-leakage violation in '{name}': found split != 'train' ({found})."
            )


def select_bank_mfm_indices(
    meta_df: pd.DataFrame,
    reals_only: bool = True,
    require_split: str = "train",
) -> np.ndarray:
    """Select crop-bank indices for MFM pretraining and enforce reals-only & split==train guards."""
    if not reals_only:
        raise ValueError("MFM pretraining requires reals_only=True.")
    sub = meta_df[(meta_df["label"].astype(int) == 0) & (meta_df["split"].astype(str) == require_split)]
    verify_reals_train_only(sub, split_col="split", name="crop_bank")
    return sub["bank_index"].to_numpy(dtype=np.int64)


def _pack_one_filler_image(task: tuple[int, str, str, int, int]) -> np.ndarray | None:
    idx, path_str, src, size, seed = task
    p = ROOT / path_str if not Path(path_str).is_absolute() else Path(path_str)
    if not p.exists():
        return None
    try:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w == size and h == size and src in ("tiny_imagenet", "imagenet64"):
                return np.asarray(rgb, dtype=np.uint8)
            h_seed = int.from_bytes(hashlib.sha256(f"{seed}:{idx}:{path_str}".encode()).digest()[:8], "big")
            rng = random.Random(h_seed)
            work = reencode_stage(rgb, rng=rng)
            crop = native_crops(work, n=1, size=size, rng=rng, mode="random")[0]
            return np.asarray(crop, dtype=np.uint8)
    except Exception:
        return None


def ensure_filler_memmap(folder: Path, selected: pd.DataFrame, size: int, seed: int, key: str):
    """Pack the exact chosen image IDs, keeping old unversioned caches untouched."""
    sub = selected[selected.origin == "filler"]
    if sub.empty:
        return None, 0
    shape = (len(sub), size, size, 3)
    cache = folder / f"selected_{size}_{key[:16]}"
    cache.mkdir(parents=True, exist_ok=True)
    data = cache / "crops.dat"
    metadata = cache / "bank_info.json"
    info = dict(shape=list(shape), seed=seed, selection=key, dtype="uint8", memmap_file="crops.dat")
    if data.exists() or metadata.exists():
        if not metadata.exists() or json.loads(metadata.read_text()) != info or not data.exists() or data.stat().st_size != int(np.prod(shape)):
            raise ValueError("Incomplete or mismatched filler cache. Use a fresh filler directory.")
    else:
        tmp = cache / "crops.partial"
        if tmp.exists():
            raise FileExistsError("Unfinished filler run. Choose a fresh filler directory.")
        mm = np.memmap(tmp, dtype=np.uint8, mode="w+", shape=shape)
        tasks = [(i, r.path, r.source, size, seed) for i, r in enumerate(sub.itertuples())]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0, len(tasks), 256):
                for i, arr in enumerate(pool.map(_pack_one_filler_image, tasks[start:start+256]), start):
                    if arr is None:
                        raise ValueError(f"Unreadable filler image {tasks[i][1]}")
                    mm[i] = arr
        mm.flush()
        del mm
        tmp.replace(data)
        metadata.write_text(json.dumps(info, indent=2))
    return np.memmap(data, dtype=np.uint8, mode="r", shape=shape), len(sub)


def _iter_bank_mfm_batches(
    bank_mm: np.memmap,
    bank_indices: np.ndarray,
    filler_mm: np.memmap | None,
    filler_indices: np.ndarray | None,
    batch_size: int,
    seed: int,
    epoch: int,
    drop_last: bool = True,
):
    """Stream shuffled uint8 batches directly from OS-mapped memmaps without caching tensors in RAM."""
    rng = np.random.default_rng(seed + epoch)
    n_bank = len(bank_indices)
    n_filler = len(filler_indices) if (filler_mm is not None and filler_indices is not None) else 0
    total = n_bank + n_filler
    perm = rng.permutation(total)
    limit = (total // batch_size) * batch_size if drop_last else total

    for start in range(0, limit, batch_size):
        chunk = perm[start : start + batch_size]
        in_bank = chunk < n_bank
        if filler_mm is None or filler_indices is None or np.all(in_bank):
            b_u8 = np.asarray(bank_mm[bank_indices[chunk]], dtype=np.uint8)
        elif not np.any(in_bank):
            b_u8 = np.asarray(filler_mm[filler_indices[chunk - n_bank]], dtype=np.uint8)
        else:
            h, w, c = bank_mm.shape[1:]
            b_u8 = np.empty((len(chunk), h, w, c), dtype=np.uint8)
            b_pos = np.flatnonzero(in_bank)
            f_pos = np.flatnonzero(~in_bank)
            b_u8[b_pos] = bank_mm[bank_indices[chunk[b_pos]]]
            b_u8[f_pos] = filler_mm[filler_indices[chunk[f_pos] - n_bank]]
        yield torch.from_numpy(b_u8).permute(0, 3, 1, 2).contiguous()


def parse_mfm_args(argv: list[str] | None = None) -> tuple[Any, argparse.Namespace]:
    p = argparse.ArgumentParser(description="Stage B1: Self-supervised MFM pretraining on real images.")
    p.add_argument("--config", type=Path, default=None, help="Path to YAML configuration file.")
    p.add_argument("--override", nargs="*", default=[], help="Optional key=val config overrides.")
    p.add_argument("--bank", action="store_true", help="Stream 64x64 real crops + filler memmap.")
    p.add_argument("--benchmark-epoch1", action="store_true", help="Stop after Epoch 1 and report time/budget.")
    p.add_argument("--resume", action="store_true", help="Resume from *_full_last.pt checkpoint.")
    args = p.parse_args(argv)
    cfg = load_config(args.config, overrides=args.override)
    return cfg, args


def main(argv: list[str] | None = None) -> None:
    cfg, cli_args = parse_mfm_args(argv)
    seed_everything(cfg.project.seed)

    device = resolve_device(cfg.project.device)
    amp_ctx_factory, scaler = setup_amp(device, cfg.project.amp_dtype)

    use_bank = bool(cli_args.bank)
    if use_bank and cfg.data.image_size != 64:
        raise ValueError("Crop bank pretraining requires 64px data")
    csv_path = Path(cfg.data.csv_dir) / f"{cfg.data.csv_prefix}mfm_train.csv"
    if cfg.data.image_size == 64:
        from spai_mini.pretrain_data import pretraining_list
        selected, csv_path, selection_key = pretraining_list(ROOT, cfg)
        print(f"Using {len(selected):,} real training images from {csv_path}")
    else:
        selection_key = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    use_ram_cache = False

    if use_bank:
        bank_dir = ROOT / cfg.data.bank_dir
        info = json.loads((bank_dir / "bank_info.json").read_text(encoding="utf-8"))
        bank_shape = tuple(int(v) for v in info["shape"])
        bank_mm = np.memmap(bank_dir / info["memmap_file"], dtype=np.uint8, mode="r", shape=bank_shape)
        meta_df = pd.read_csv(bank_dir / "meta.csv")
        bank_indices = select_bank_mfm_indices(meta_df, reals_only=True, require_split="train")

        filler_mm: np.memmap | None = None
        filler_indices: np.ndarray | None = None
        n_filler = 0
        bank_paths = meta_df.loc[meta_df.bank_index.isin(bank_indices), "path"]
        if set(bank_paths) != set(selected.loc[selected.origin == "train", "path"]):
            raise ValueError("Real images in the bank differ from the training list")
        if cfg.data.mfm_filler_bank_dir:
            filler_mm, n_filler = ensure_filler_memmap(
                ROOT / cfg.data.mfm_filler_bank_dir, selected,
                cfg.data.image_size, cfg.project.seed, selection_key,
            )
            filler_indices = np.arange(n_filler, dtype=np.int64)
        total_mfm_items = len(bank_indices) + n_filler
        print(
            f"MFM --bank stream: crop_bank train reals={len(bank_indices):,}, "
            f"filler train reals={n_filler:,}, total={total_mfm_items:,}",
            flush=True,
        )
        vis_u8 = np.asarray(bank_mm[bank_indices[: min(8, len(bank_indices))]], dtype=np.uint8)
        vis_batch = (torch.from_numpy(vis_u8).permute(0, 3, 1, 2).float() / 255.0).to(device)
    else:
        use_ram_cache = not cfg.data.use_imagenet32
        if use_ram_cache:
            cached_u8 = _load_cached_reals_tensor(
                csv_path, ROOT, cfg.data.image_size, workers=max(4, cfg.data.num_workers * 2)
            )
            ds = TensorDataset(cached_u8)
            loader = DataLoader(
                ds,
                batch_size=cfg.mfm.batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=bool(cfg.data.pin_memory) and torch.cuda.is_available(),
                drop_last=True,
            )
            vis_batch = (cached_u8[:8].float() / 255.0).to(device)
        else:
            loader = build_dataloader(
                csv_path,
                cfg,
                mode="mfm",
                batch_size=cfg.mfm.batch_size,
                shuffle=True,
                reals_only=True,
                drop_last=True,
            )
            vis_ds = ImageCSVDataset(
                csv_path, root_dir=ROOT, mode="eval", image_size=cfg.data.image_size, reals_only=True
            )
            vis_batch = torch.stack([vis_ds[i][0] for i in range(min(8, len(vis_ds)))], dim=0).to(device)

    model = build_mfm_model(cfg).to(device)
    enc_params = sum(p.numel() for p in model.encoder.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    print(f"MFMModel | encoder params={enc_params:,} | total params={total_params:,} | device={device}", flush=True)

    optimizer = ManualAdamW(
        model.parameters(),
        lr=cfg.mfm.lr,
        betas=tuple(cfg.mfm.betas),
        weight_decay=cfg.mfm.weight_decay,
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        total_epochs=cfg.mfm.epochs,
        warmup_epochs=cfg.mfm.warmup_epochs,
        min_lr=cfg.mfm.min_lr,
    )

    exp_name = cfg.project.experiment_name
    encoder_ckpt = Path(cfg.mfm.checkpoint_out)
    best_encoder_ckpt = encoder_ckpt.with_name(f"{encoder_ckpt.stem}_best{encoder_ckpt.suffix}")
    full_last_name = "mfm_full_last.pt" if not use_bank else f"{encoder_ckpt.stem}_full_last{encoder_ckpt.suffix}"
    full_last_ckpt = Path(cfg.project.weights_dir) / full_last_name
    fig_sub = "mfm" if not use_bank else exp_name
    fig_dir = Path(cfg.project.results_dir) / "figures" / fig_sub

    best_loss = math.inf
    start_epoch = 1
    if cli_args.resume and not full_last_ckpt.exists():
        raise FileNotFoundError(full_last_ckpt)
    if cli_args.resume:
        meta_ckpt = load_checkpoint(full_last_ckpt, model, optimizer, map_location=device, strict=True)
        prev = meta_ckpt.get("extra", {})
        if prev.get("selection_key") != selection_key or prev.get("use_bank") != use_bank:
            raise ValueError("Cannot resume with a different or unrecorded pretraining list")
        last_ep = int(meta_ckpt.get("epoch", 0))
        prev_best = meta_ckpt.get("best_metric")
        if prev_best is not None:
            best_loss = float(prev_best)
        for _ in range(last_ep):
            scheduler.step()
        start_epoch = last_ep + 1
        print(f"Resumed MFM from {full_last_ckpt} (epoch={last_ep}, best_loss={best_loss:.4f})", flush=True)
    else:
        hist_csv = Path(cfg.project.runs_dir) / exp_name / "history.csv"
        if hist_csv.exists():
            hist_csv.unlink()

    logger = MetricLogger(Path(cfg.project.runs_dir) / exp_name)

    if start_epoch > 1 and "rng" in meta_ckpt.get("extra", {}):
        extra = meta_ckpt["extra"]
        torch.set_rng_state(extra["rng"].cpu())
        if torch.cuda.is_available() and extra.get("gpu_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in extra["gpu_rng"]])
        if scaler is not None and extra.get("amp"):
            scaler.load_state_dict(extra["amp"])
    for epoch in range(start_epoch, cfg.mfm.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        total_sum = 0.0
        freq_sum = 0.0
        l1_sum = 0.0
        n_items = 0

        if use_bank:
            n_batches = total_mfm_items // cfg.mfm.batch_size
            batch_iter = _iter_bank_mfm_batches(
                bank_mm,
                bank_indices,
                filler_mm,
                filler_indices,
                batch_size=cfg.mfm.batch_size,
                seed=cfg.project.seed,
                epoch=epoch,
                drop_last=True,
            )
            pbar = tqdm(batch_iter, total=n_batches, desc=f"MFM Epoch {epoch}/{cfg.mfm.epochs}", leave=False)
        else:
            pbar = tqdm(loader, desc=f"MFM Epoch {epoch}/{cfg.mfm.epochs}", leave=False)

        for batch in pbar:
            if use_bank:
                x_u8 = batch.to(device, non_blocking=True)
                x = x_u8.float() / 255.0
                # Random horizontal flip equally on streamed real patches
                flip_mask = (torch.rand(x.shape[0], 1, 1, 1, device=device) < 0.5)
                x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)
            elif use_ram_cache:
                (x_u8,) = batch
                x_u8 = x_u8.to(device, non_blocking=True)
                x = _augment_batch_tensor(x_u8)
            else:
                x, _ = batch
                x = x.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx_factory():
                x_hat, _, mask_kept = model(
                    x,
                    r_min=cfg.mfm.mask_radius_min,
                    r_max=cfg.mfm.mask_radius_max,
                )
                loss, freq_loss, l1_loss = mfm_frequency_loss(
                    x_hat,
                    x,
                    mask_kept,
                    pixel_l1_weight=cfg.mfm.pixel_l1_weight,
                )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            bs = x.shape[0]
            total_sum += float(loss.item()) * bs
            freq_sum += float(freq_loss.item()) * bs
            l1_sum += float(l1_loss.item()) * bs
            n_items += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        ep_sec = time.perf_counter() - ep_t0
        mean_loss = total_sum / max(1, n_items)
        mean_freq = freq_sum / max(1, n_items)
        mean_l1 = l1_sum / max(1, n_items)

        logger.log(
            epoch,
            {"train_loss": mean_loss, "freq_loss": mean_freq, "l1_loss": mean_l1, "lr": lr_now, "epoch_sec": ep_sec},
        )
        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.mfm.epochs:
            print(
                f"Epoch {epoch:03d}/{cfg.mfm.epochs} ({ep_sec:.1f}s) | loss={mean_loss:.4f} | "
                f"freq={mean_freq:.4f} | l1={mean_l1:.4f} | lr={lr_now:.6f}",
                flush=True,
            )

        if mean_loss < best_loss:
            best_loss = mean_loss
            save_checkpoint(best_encoder_ckpt, model.encoder, epoch=epoch, best_metric=best_loss)

        if epoch == 1 or (cfg.mfm.vis_every > 0 and epoch % cfg.mfm.vis_every == 0) or epoch == cfg.mfm.epochs:
            save_reconstruction_figure(
                model,
                vis_batch,
                fig_dir / f"mfm_recon_epoch_{epoch:03d}.png",
                epoch=epoch,
                r_min=cfg.mfm.mask_radius_min,
                r_max=cfg.mfm.mask_radius_max,
            )

        if epoch == 1:
            est_total_min = (ep_sec * cfg.mfm.epochs) / 60.0
            print(
                f"[Timing Budget] Epoch 1 took {ep_sec:.2f}s -> estimated {cfg.mfm.epochs} epochs = {est_total_min:.1f} min.",
                flush=True,
            )
        save_checkpoint(encoder_ckpt, model.encoder, epoch=epoch, best_metric=best_loss)
        extra = {"selection_key":selection_key, "use_bank":use_bank, "rng":torch.get_rng_state(), "gpu_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 "amp":scaler.state_dict() if scaler is not None else None, "schedule_epoch":scheduler.last_epoch}
        save_checkpoint(full_last_ckpt, model, optimizer, epoch=epoch, best_metric=best_loss, extra=extra)
        if cli_args.benchmark_epoch1 and epoch==1:
            print("Stopping after Epoch 1 (--benchmark-epoch1 requested).", flush=True)
            break

    logger.close()
    print(f"MFM pretraining complete. Saved encoder checkpoint to {encoder_ckpt} (best_loss={best_loss:.4f})", flush=True)


if __name__ == "__main__":
    main()
