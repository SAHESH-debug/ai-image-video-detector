"""Build deterministic uint8 numpy.memmap crop bank from data/csv/v2_{train,val,test}.csv.

Preprocessing order per source image (strictly label-independent):
    1. Open original image -> record orig_w, orig_h
    2. Derive deterministic RNG solely from (global_seed, row_idx, path)
    3. reencode_stage(img, rng) on the FULL-resolution image (JPEG p=0.5 / H.264 p=0.2)
    4. native_crops(img, n=K, size=64, rng, mode="random")  [or resize_whole if --crop-mode resize]
    5. Store crops in uint8 numpy.memmap (`crops.dat`) + `meta.csv` + `bank_info.json`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import load_config
from spai_mini.preprocess import native_crops, reencode_stage, resize_whole

META_COLUMNS = [
    "bank_index",
    "path",
    "label",
    "domain",
    "source",
    "generator",
    "split",
    "orig_w",
    "orig_h",
    "upscaled",
]


def _seed_for_row(global_seed: int, row_idx: int, path_str: str) -> int:
    """Deterministic per-image RNG seed derived strictly without touching `label`."""
    msg = f"{global_seed}:{row_idx}:{path_str}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    return int.from_bytes(digest[:8], "big")


def _stratified_sample_df(df: pd.DataFrame, max_images: int, seed: int) -> pd.DataFrame:
    """Sample up to `max_images` stratified proportionally over (split, domain, label, generator)."""
    if max_images <= 0 or len(df) <= max_images:
        return df.reset_index(drop=True)

    frac = float(max_images) / float(len(df))
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    # Keep at least 1 item per populated stratum while approximating proportional allocation.
    for _, grp in df.groupby(["split", "domain", "label", "generator"], sort=True):
        want = max(1, int(round(len(grp) * frac)))
        want = min(len(grp), want)
        chosen_idx = rng.choice(len(grp), size=want, replace=False)
        parts.append(grp.iloc[sorted(chosen_idx.tolist())])

    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) > max_images:
        keep_idx = sorted(rng.choice(len(sampled), size=max_images, replace=False).tolist())
        sampled = sampled.iloc[keep_idx]
    return sampled.reset_index(drop=True)


def load_manifest_rows(
    csv_dir: Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
    max_images: int = 0,
    seed: int = 42,
) -> pd.DataFrame:
    """Load `v2_{train,val,test}.csv` and optionally stratify-sample `max_images`."""
    dfs: list[pd.DataFrame] = []
    for sp in splits:
        p = csv_dir / f"v2_{sp}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Expected split CSV not found: {p}")
        df = pd.read_csv(p)
        df["split"] = sp
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    if max_images > 0:
        combined = _stratified_sample_df(combined, max_images=max_images, seed=seed)
    return combined.reset_index(drop=True)


def _process_single_row(
    task: tuple[int, dict[str, Any], Path, int, str, int, int, float, float],
) -> tuple[int, np.ndarray, int, int, int]:
    """Worker: run label-independent full-res re-encode + crop extraction for one image row."""
    row_idx, row, root_dir, k_crops, crop_mode, size, global_seed, p_jpeg, p_h264 = task
    rel_p = Path(str(row["path"]))
    full_p = rel_p if rel_p.is_absolute() else root_dir / rel_p
    row_seed = _seed_for_row(global_seed, row_idx, str(row["path"]))
    rng = random.Random(row_seed)

    with Image.open(full_p) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        upscaled = 1 if min(orig_w, orig_h) < size else 0
        reenc = reencode_stage(rgb, rng=rng, p_jpeg=p_jpeg, p_h264=p_h264) if row["split"] == "train" else rgb
        if crop_mode == "native":
            pil_crops = native_crops(reenc, n=k_crops, size=size, rng=rng if row["split"]=="train" else random.Random(global_seed), mode="random" if row["split"]=="train" else "texture")
        elif crop_mode == "resize":
            # In resize mode, apply randomized resampler per crop index on train (deterministic on val/test)
            is_train = str(row["split"]) == "train"
            pil_crops = [
                resize_whole(reenc, size=size, rng=rng, train=is_train) for _ in range(k_crops)
            ]
        else:
            raise ValueError(f"Unsupported crop_mode: {crop_mode}")

    arr = np.stack([np.asarray(c, dtype=np.uint8) for c in pil_crops], axis=0)
    return row_idx, arr, orig_w, orig_h, upscaled


def build_crop_bank(
    manifest_df: pd.DataFrame,
    out_dir: Path,
    root_dir: Path = ROOT,
    crop_mode: str = "native",
    k_train: int = 2,
    k_eval: int = 2,
    size: int = 64,
    seed: int = 42,
    workers: int = 4,
    batch_size: int = 128,
    p_jpeg: float = 0.5,
    p_h264: float = 0.2,
) -> dict[str, Any]:
    """Extract deterministic uint8 crop memmap + metadata CSV into `out_dir`."""
    if len(manifest_df) == 0:
        raise RuntimeError("Empty manifest DataFrame provided to build_crop_bank.")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = manifest_df.to_dict("records")
    k_per_row = [k_train if str(r["split"]) == "train" else k_eval for r in rows]
    total_crops = sum(k_per_row)
    est_bytes = total_crops * size * size * 3
    free_bytes = shutil.disk_usage(out_dir).free

    print(
        f"Crop bank plan: {len(rows):,} source images -> {total_crops:,} crops "
        f"({size}x{size}x3 uint8), estimated disk = {est_bytes / (1024**2):.1f} MB "
        f"(free = {free_bytes / (1024**3):.2f} GB), crop_mode={crop_mode}, workers={workers}",
        flush=True,
    )
    if est_bytes > free_bytes * 0.9:
        raise RuntimeError(
            f"Insufficient disk space: need {est_bytes / (1024**2):.1f} MB, "
            f"only {free_bytes / (1024**2):.1f} MB free."
        )

    memmap_path = out_dir / "crops.dat"
    if memmap_path.exists():
        raise FileExistsError("Use --out-dir with a fresh folder for the new crop bank")
    mm = np.memmap(memmap_path, dtype=np.uint8, mode="w+", shape=(total_crops, size, size, 3))

    offsets = np.zeros(len(rows), dtype=np.int64)
    cur = 0
    for i, k in enumerate(k_per_row):
        offsets[i] = cur
        cur += k

    meta_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    tasks = [
        (i, r, root_dir, k_per_row[i], crop_mode, size, seed, p_jpeg, p_h264)
        for i, r in enumerate(rows)
    ]

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for start in range(0, len(tasks), batch_size):
            chunk = tasks[start : start + batch_size]
            results = list(pool.map(_process_single_row, chunk))
            for row_idx, arr, orig_w, orig_h, upscaled in results:
                off = int(offsets[row_idx])
                k = arr.shape[0]
                mm[off : off + k] = arr
                rec = rows[row_idx]
                for c_idx in range(k):
                    meta_rows.append(
                        {
                            "bank_index": off + c_idx,
                            "path": str(rec["path"]),
                            "label": int(rec["label"]),
                            "domain": str(rec["domain"]),
                            "source": str(rec["source"]),
                            "generator": str(rec["generator"]),
                            "split": str(rec["split"]),
                            "orig_w": int(orig_w),
                            "orig_h": int(orig_h),
                            "upscaled": int(upscaled),
                        }
                    )
            done = min(start + batch_size, len(tasks))
            if done % (batch_size * 4) == 0 or done == len(tasks):
                elapsed = time.perf_counter() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (len(tasks) - done) / max(rate, 1e-6)
                print(
                    f"  processed {done:,}/{len(tasks):,} images "
                    f"({rate:.1f} img/s, elapsed {elapsed:.1f}s, eta {eta:.1f}s)",
                    flush=True,
                )

    mm.flush()
    del mm

    meta_df = pd.DataFrame(meta_rows)[META_COLUMNS]
    meta_path = out_dir / "meta.csv"
    meta_df.to_csv(meta_path, index=False)

    info = {
        "memmap_file": "crops.dat",
        "dtype": "uint8",
        "shape": [int(total_crops), int(size), int(size), 3],
        "size": int(size),
        "crop_mode": crop_mode,
        "k_train": int(k_train),
        "k_eval": int(k_eval),
        "p_jpeg": p_jpeg, "p_h264": p_h264,
        "seed": int(seed),
        "n_source_images": int(len(rows)),
        "disk_mb": round(est_bytes / (1024**2), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    info_path = out_dir / "bank_info.json"
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Wrote crop bank -> {out_dir} ({info['disk_mb']} MB, {info['elapsed_sec']}s)", flush=True)
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Mini-SPAI v2 crop bank memmap + metadata.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "data" / "csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "crop_bank")
    parser.add_argument("--root-dir", type=Path, default=ROOT)
    parser.add_argument("--crop-mode", choices=["native", "resize"], default="native")
    parser.add_argument("--k-train", type=int, default=None)
    parser.add_argument("--k-eval", type=int, default=2)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--max-images", type=int, default=0, help="0 = full set; >0 = stratified subset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    df = load_manifest_rows(
        args.csv_dir,
        splits=("train", "val", "test"),
        max_images=args.max_images,
        seed=args.seed,
    )
    build_crop_bank(
        df,
        out_dir=args.out_dir,
        root_dir=args.root_dir,
        crop_mode=args.crop_mode,
        k_train=args.k_train or cfg.data.crops_per_image,
        p_jpeg=cfg.aug.reencode_p_jpeg, p_h264=cfg.aug.reencode_p_h264,
        k_eval=args.k_eval,
        size=args.size,
        seed=args.seed,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
