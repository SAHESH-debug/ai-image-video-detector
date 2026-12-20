"""Prepare upsampled 224x224 CIFAKE test images and run official SPAI inference."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import load_config, seed_everything
from spai_mini.metrics import (
    accuracy_score_manual,
    bootstrap_ci,
    compute_binary_metrics,
    roc_auc_score_manual,
    upsert_metrics_row,
)


def collect_csv_samples(csv_path: Path, max_images: int, seed: int) -> list[tuple[Path, int]]:
    """Collect up to `max_images` (0 = all) samples (path, label) from a dataset manifest CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV manifest not found: {csv_path}")
    rows: list[tuple[Path, int]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = Path(r["path"])
            full = p if p.is_absolute() else ROOT / p
            if full.exists():
                rows.append((full, int(r["label"])))
    if max_images > 0 and len(rows) > max_images:
        rng = random.Random(seed)
        reals = [s for s in rows if s[1] == 0]
        fakes = [s for s in rows if s[1] == 1]
        if reals and fakes:
            half = max_images // 2
            reals_s = rng.sample(reals, min(half, len(reals)))
            fakes_s = rng.sample(fakes, min(max_images - len(reals_s), len(fakes)))
            rows = reals_s + fakes_s
        else:
            rows = rng.sample(rows, max_images)
    return rows


def collect_test_samples(cifake_dir: Path, max_images: int, seed: int) -> list[tuple[Path, int]]:
    """Collect a balanced sample of (image_path, label) from CIFAKE test split (0=real, 1=fake)."""
    reals = sorted((cifake_dir / "test" / "REAL").glob("*"))
    fakes = sorted((cifake_dir / "test" / "FAKE").glob("*"))
    if not reals or not fakes:
        raise FileNotFoundError(
            f"CIFAKE test images not found under {cifake_dir / 'test'}. Run scripts/download_cifake.py first."
        )

    if max_images > 0:
        rng = random.Random(seed)
        half = max_images // 2
        reals = rng.sample(reals, min(half, len(reals)))
        fakes = rng.sample(fakes, min(max_images - len(reals), len(fakes)))

    samples = [(p, 0) for p in reals] + [(p, 1) for p in fakes]
    return samples


def prepare_upsampled_folder(
    samples: list[tuple[Path, int]],
    out_dir: Path,
    upsample_size: int = 224,
) -> Path:
    """Upsample 32x32 images to 224x224 (bicubic) for official SPAI inference and write manifest CSV."""
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "class", "split", "orig_path"])
        for idx, (src_path, label) in enumerate(tqdm(samples, desc=f"Upsampling to {upsample_size}x{upsample_size}")):
            dst_name = f"{upsample_size}px_{idx:05d}_{'fake' if label == 1 else 'real'}_{src_path.name}"
            dst_path = img_dir / dst_name
            if not dst_path.exists():
                if upsample_size <= 0 and src_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    shutil.copy2(src_path, dst_path)
                else:
                    with Image.open(src_path) as im:
                        im_rgb = im.convert("RGB")
                        if upsample_size > 0 and im_rgb.size != (upsample_size, upsample_size):
                            im_rgb = im_rgb.resize((upsample_size, upsample_size), resample=Image.Resampling.BICUBIC)
                        im_rgb.save(dst_path, quality=95)
            writer.writerow([str(dst_path.resolve()), label, "test", str(src_path)])

    return manifest_path


def main() -> None:
    default_spai_py = Path(".venv_spai/Scripts/python.exe")
    if not default_spai_py.exists():
        default_spai_py = Path(sys.executable)

    parser = argparse.ArgumentParser(description="Run official SPAI zero-shot inference on CIFAKE or v2/realworld CSVs.")
    parser.add_argument("--config", type=Path, default=Path("configs/detector_clean.yaml"))
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--csv", type=Path, default=None, help="Optional dataset CSV manifest (path,label,...) instead of CIFAKE.")
    parser.add_argument("--set-name", type=str, default="", help="Optional test_set tag for metrics/predictions filenames.")
    parser.add_argument("--native-res", action="store_true", help="Keep native resolution (sets upsample_size=0).")
    parser.add_argument("--spai-repo", type=Path, default=Path("official_spai_repo"), help="Path to cloned mever-team/spai repo.")
    parser.add_argument("--spai-python", type=str, default=str(default_spai_py), help="Python executable for the official SPAI environment.")
    parser.add_argument("--max-images", type=int, default=100, help="Number of test images (0 = all).")
    parser.add_argument("--upsample-size", type=int, default=224, help="Bicubic resize target for official ViT-B/16 SPAI (0 = native).")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size for official SPAI.")
    parser.add_argument("--feature-extraction-batch", type=int, default=32, help="MODEL.FEATURE_EXTRACTION_BATCH for 8GB VRAM safety.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers for official SPAI inference.")
    parser.add_argument("--work-dir", type=Path, default=Path("data/processed/official_spai_eval"))
    parser.add_argument("--prepare-only", action="store_true", help="Only prepare images and manifest without calling SPAI.")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    seed_everything(cfg.project.seed)

    upsample_sz = 0 if args.native_res else int(args.upsample_size)
    if args.csv is not None:
        csv_p = args.csv if args.csv.is_absolute() else ROOT / args.csv
        samples = collect_csv_samples(csv_p, max_images=args.max_images, seed=cfg.project.seed)
        if not samples:
            print(f"No images found in {csv_p}; skipping official SPAI.")
            return
        tag_base = args.set_name or csv_p.stem
        manifest_path = prepare_upsampled_folder(samples, args.work_dir, upsample_size=upsample_sz)
    else:
        cifake_dir = Path(cfg.data.raw_cifake_dir)
        samples = collect_test_samples(cifake_dir, max_images=args.max_images, seed=cfg.project.seed)
        tag_base = args.set_name or "cifake"
        manifest_path = prepare_upsampled_folder(samples, args.work_dir, upsample_size=upsample_sz)
    print(f"Prepared {len(samples)} images (size={'native' if upsample_sz <= 0 else upsample_sz}) at {manifest_path}")

    if args.prepare_only:
        return

    weights_path = args.spai_repo / "weights" / "spai.pth"
    if not args.spai_repo.exists() or not weights_path.exists():
        print(
            "\nOfficial SPAI repo or weights not found.\n"
            "To run official SPAI inference:\n"
            f"  1. git clone https://github.com/mever-team/spai.git {args.spai_repo}\n"
            f"  2. Download official checkpoint spai.pth per repo README into {weights_path}\n"
            "  3. Install its dependencies (use a separate env if needed) and re-run this script with --spai-python <path_to_python>\n"
        )
        return

    output_dir = (Path(cfg.project.results_dir) / "official_spai").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    col_tag = f"{tag_base}_n{len(samples)}"
    cmd = [
        str(Path(args.spai_python).resolve()) if Path(args.spai_python).exists() else args.spai_python,
        "-m",
        "spai",
        "infer",
        "--cfg",
        "./configs/spai.yaml",
        "--model",
        "./weights/spai.pth",
        "--batch-size",
        str(args.batch_size),
        "--input",
        str(manifest_path.resolve()),
        "--split",
        "test",
        "--output",
        str(output_dir),
        "--tag",
        col_tag,
        "--opt",
        "DATA.NUM_WORKERS",
        str(args.num_workers),
        "--opt",
        "MODEL.FEATURE_EXTRACTION_BATCH",
        str(args.feature_extraction_batch),
    ]
    if args.num_workers == 0:
        cmd.extend(["--opt", "DATA.TEST_PREFETCH_FACTOR", "None"])
    print(f"Running official SPAI in {args.spai_repo}: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(args.spai_repo), check=True)
    print(f"Official SPAI inference finished. Outputs saved under {output_dir}")

    pred_csv = output_dir / "manifest.csv"
    col_name = col_tag
    if pred_csv.exists():
        y_true_list: list[int] = []
        y_prob_list: list[float] = []
        orig_paths: list[str] = []
        with pred_csv.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                y_true_list.append(int(r["class"]))
                y_prob_list.append(float(r[col_name]))
                orig_paths.append(r.get("orig_path", r.get("image", "")))
        y_true = np.asarray(y_true_list, dtype=np.int64)
        y_prob = np.asarray(y_prob_list, dtype=np.float64)
        test_label = args.set_name if args.set_name else ("clean" if args.max_images == 0 and args.csv is None else col_tag)

        pred_dir = Path(cfg.project.results_dir) / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        out_csv = pred_dir / f"official_spai_zeroshot_{test_label}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "label", "prob", "pred_05"])
            for op, yt, yp in zip(orig_paths, y_true_list, y_prob_list):
                w.writerow([op, yt, f"{yp:.6f}", int(yp >= 0.5)])

        if np.any(y_true == 0) and np.any(y_true == 1):
            metrics = compute_binary_metrics(y_true, y_prob)
            _, auc_lo, auc_hi = bootstrap_ci(y_true, y_prob, roc_auc_score_manual, n_boot=1000, seed=cfg.project.seed)
            _, acc_lo, acc_hi = bootstrap_ci(
                y_true,
                y_prob,
                lambda yt, yp: accuracy_score_manual(yt, (yp >= 0.5).astype(np.int64)),
                n_boot=1000,
                seed=cfg.project.seed,
            )
            row = {
                "model": "official_spai_zeroshot",
                "test_set": test_label,
                **metrics,
                "auc_ci_low": auc_lo,
                "auc_ci_high": auc_hi,
                "acc_05_ci_low": acc_lo,
                "acc_05_ci_high": acc_hi,
            }
            metrics_csv = Path(cfg.project.results_dir) / "metrics.csv"
            upsert_metrics_row(metrics_csv, row)
            np.savez(pred_dir / f"official_spai_zeroshot_{test_label}.npz", y_true=y_true, y_prob=y_prob)
            print(
                f"[official_spai_zeroshot | {test_label}] ROC-AUC={metrics['roc_auc']:.4f} "
                f"| AP={metrics['ap']:.4f} | Acc@0.5={metrics['acc_05']:.4f} -> logged to {metrics_csv}"
            )
        else:
            acc = accuracy_score_manual(y_true, (y_prob >= 0.5).astype(np.int64))
            print(
                f"[official_spai_zeroshot | {test_label}] single-class n={len(y_true)} | "
                f"mean_p={y_prob.mean():.4f} | acc@0.5={acc:.4f} -> saved {out_csv}"
            )


if __name__ == "__main__":
    main()
