"""Generate robustness corruption test sets from data/csv/test.csv."""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import parse_config_args, seed_everything
from spai_mini.datasets import apply_dft_gaussian_blur

CORRUPTION_SPECS = [
    "jpeg90",
    "jpeg75",
    "jpeg50",
    "blur05",
    "blur10",
    "resize24",
    "noise002",
]


def corrupt_image(img: Image.Image, spec: str, rng: np.random.Generator) -> tuple[Image.Image, str]:
    """Apply a named corruption to a 32x32 RGB image and return (corrupted_image, extension)."""
    if spec == "jpeg90":
        return img, ".jpg"
    if spec == "jpeg75":
        return img, ".jpg"
    if spec == "jpeg50":
        return img, ".jpg"
    if spec == "blur05":
        return apply_dft_gaussian_blur(img, sigma=0.5), ".png"
    if spec == "blur10":
        return apply_dft_gaussian_blur(img, sigma=1.0), ".png"
    if spec == "resize24":
        down = img.resize((24, 24), resample=Image.Resampling.BICUBIC)
        up = down.resize((32, 32), resample=Image.Resampling.BICUBIC)
        return up, ".png"
    if spec == "noise002":
        arr = np.asarray(img, dtype=np.float32) / 255.0
        noisy = arr + rng.normal(loc=0.0, scale=0.02, size=arr.shape).astype(np.float32)
        noisy_u8 = np.clip(np.round(noisy * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_u8, mode="RGB"), ".png"
    raise ValueError(f"Unknown corruption spec: {spec}")


def save_corrupted(img: Image.Image, out_path: Path, spec: str) -> None:
    """Save corrupted image with exact JPEG quality for JPEG specs or lossless PNG otherwise."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if spec == "jpeg90":
        img.save(out_path, format="JPEG", quality=90)
    elif spec == "jpeg75":
        img.save(out_path, format="JPEG", quality=75)
    elif spec == "jpeg50":
        img.save(out_path, format="JPEG", quality=50)
    else:
        img.save(out_path, format="PNG")


def _process_one(
    args: tuple[int, dict[str, str], Path, dict[str, str], int]
) -> dict[str, dict[str, str | int]]:
    idx, row, out_root, rel_spec_dirs, seed = args
    src_path = ROOT / row["path"]
    label = int(row["label"])
    cls_name = "FAKE" if label == 1 else "REAL"
    stem = Path(row["path"]).stem
    per_img_rng = np.random.default_rng(seed + idx)

    out_entries: dict[str, dict[str, str | int]] = {}
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        for spec in CORRUPTION_SPECS:
            corrupted, ext = corrupt_image(rgb, spec, per_img_rng)
            fname = f"{idx:05d}_{stem}{ext}"
            dst_path = out_root / spec / cls_name / fname
            save_corrupted(corrupted, dst_path, spec)
            out_entries[spec] = {
                "path": f"{rel_spec_dirs[spec]}/{cls_name}/{fname}",
                "label": label,
                "split": "test",
                "source": f"cifake_{spec}",
            }
    return out_entries


def main() -> None:
    cfg, _ = parse_config_args("Generate corrupted test sets from CIFAKE test.csv")
    seed_everything(cfg.project.seed)

    csv_dir = Path(cfg.data.csv_dir)
    test_csv = csv_dir / "test.csv"
    if not test_csv.exists():
        raise FileNotFoundError(f"Missing {test_csv}. Run scripts/make_splits.py first.")

    with test_csv.open("r", newline="", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))

    out_root = Path(cfg.data.processed_dir) / "corruptions"
    abs_root = ROOT.resolve()

    rows_by_spec: dict[str, list[dict[str, str | int]]] = {spec: [] for spec in CORRUPTION_SPECS}
    rel_spec_dirs: dict[str, str] = {}
    for spec in CORRUPTION_SPECS:
        spec_dir = out_root / spec
        (spec_dir / "REAL").mkdir(parents=True, exist_ok=True)
        (spec_dir / "FAKE").mkdir(parents=True, exist_ok=True)
        rel_spec_dirs[spec] = spec_dir.resolve().relative_to(abs_root).as_posix()

    tasks = [(idx, row, out_root, rel_spec_dirs, cfg.project.seed) for idx, row in enumerate(test_rows)]
    workers = max(1, int(cfg.data.num_workers) * 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for res in tqdm(pool.map(_process_one, tasks), total=len(tasks), desc="Generating 7 corruption sets"):
            for spec in CORRUPTION_SPECS:
                rows_by_spec[spec].append(res[spec])

    for spec in CORRUPTION_SPECS:
        out_csv = csv_dir / f"test_{spec}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "source"])
            writer.writeheader()
            writer.writerows(rows_by_spec[spec])
        print(f"Wrote {len(rows_by_spec[spec])} corrupted samples -> {out_csv}")


if __name__ == "__main__":
    main()
