"""Generate stratified train/val/test CSV splits and MFM reals-only CSV."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import parse_config_args, seed_everything

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_class_dir(folder: Path, label: int, split: str, source: str, root: Path) -> list[dict[str, str | int]]:
    """Collect image rows relative to `root` from a class directory."""
    if not folder.exists():
        raise FileNotFoundError(f"Expected dataset directory not found: {folder}")
    abs_root = root.resolve()
    abs_folder = folder.resolve()
    rel_folder = abs_folder.relative_to(abs_root).as_posix()
    rows: list[dict[str, str | int]] = []
    for name in sorted(p.name for p in abs_folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
        rows.append({"path": f"{rel_folder}/{name}", "label": label, "split": split, "source": source})
    if not rows:
        raise RuntimeError(f"No images found in {folder}")
    return rows


def _collect_imagenet32(imagenet_dir: Path, root: Path) -> list[dict[str, str | int]]:
    """Recursively collect real images from an optional ImageNet32 directory."""
    if not imagenet_dir.exists():
        raise FileNotFoundError(
            f"data.use_imagenet32=True, but directory does not exist: {imagenet_dir}"
        )
    abs_root = root.resolve()
    rows: list[dict[str, str | int]] = []
    for path in sorted(imagenet_dir.resolve().rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            rel = path.relative_to(abs_root).as_posix()
            rows.append({"path": rel, "label": 0, "split": "train", "source": "imagenet32"})
    if not rows:
        raise RuntimeError(f"No images found under ImageNet32 directory: {imagenet_dir}")
    return rows


def write_csv(path: Path, rows: list[dict[str, str | int]]) -> None:
    """Write dataset rows with standard schema `path,label,split,source`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "source"])
        writer.writeheader()
        writer.writerows(rows)


def stratified_train_val_split(
    rows: list[dict[str, str | int]],
    val_fraction: float,
    seed: int,
) -> tuple[list[dict[str, str | int]], list[dict[str, str | int]]]:
    """Stratified train/val split using per-class NumPy permutations.

    Formula (for each class c with N_c samples and val fraction p in (0, 1)):
        perm_c = rng.permutation(N_c)
        n_val_c = max(1, round(N_c * p))
        val_c = perm_c[:n_val_c],  train_c = perm_c[n_val_c:]
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must lie in (0, 1), got {val_fraction}")
    by_label: dict[int, list[dict[str, str | int]]] = {}
    for row in rows:
        by_label.setdefault(int(row["label"]), []).append(row)

    rng = np.random.default_rng(seed)
    train_out: list[dict[str, str | int]] = []
    val_out: list[dict[str, str | int]] = []
    for label in sorted(by_label):
        cls_rows = by_label[label]
        n_cls = len(cls_rows)
        n_val = int(math.ceil(n_cls * float(val_fraction)))
        n_val = max(1, min(n_cls - 1, n_val))
        perm = rng.permutation(n_cls)
        for i in perm[:n_val]:
            val_out.append({**cls_rows[int(i)], "split": "val"})
        for i in perm[n_val:]:
            train_out.append({**cls_rows[int(i)], "split": "train"})

    train_perm = rng.permutation(len(train_out))
    val_perm = rng.permutation(len(val_out))
    return [train_out[int(i)] for i in train_perm], [val_out[int(i)] for i in val_perm]


def main() -> None:
    cfg, _ = parse_config_args("Create stratified CIFAKE splits and MFM pretraining CSV")
    seed_everything(cfg.project.seed)

    raw_dir = Path(cfg.data.raw_cifake_dir)
    csv_dir = Path(cfg.data.csv_dir)

    train_real = _collect_class_dir(raw_dir / "train" / "REAL", label=0, split="train", source="cifake", root=ROOT)
    train_fake = _collect_class_dir(raw_dir / "train" / "FAKE", label=1, split="train", source="cifake", root=ROOT)
    all_train = train_real + train_fake

    train_rows, val_rows = stratified_train_val_split(
        all_train,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.project.seed,
    )

    test_real = _collect_class_dir(raw_dir / "test" / "REAL", label=0, split="test", source="cifake", root=ROOT)
    test_fake = _collect_class_dir(raw_dir / "test" / "FAKE", label=1, split="test", source="cifake", root=ROOT)
    test_rows = test_real + test_fake

    # Different filenames can encode identical images. Give test files priority.
    from hashlib import sha256
    seen = {sha256((ROOT/r["path"]).read_bytes()).digest() for r in test_rows}
    def unique_rows(rows):
        for row in rows:
            digest=sha256((ROOT/row["path"]).read_bytes()).digest()
            if digest not in seen:
                seen.add(digest)
                yield row
    val_rows=list(unique_rows(val_rows))
    train_rows=list(unique_rows(train_rows))
    # Strict anti-leakage MFM pretraining set: train reals ONLY (no val, no test, no fakes)
    mfm_rows = [dict(r) for r in train_rows if int(r["label"]) == 0]
    if cfg.data.use_imagenet32:
        imagenet_rows = _collect_imagenet32(Path(cfg.data.imagenet32_dir), root=ROOT)
        mfm_rows.extend(imagenet_rows)

    # Sanity assertions against data leakage
    train_paths = {r["path"] for r in train_rows}
    val_paths = {r["path"] for r in val_rows}
    test_paths = {r["path"] for r in test_rows}
    mfm_paths = {r["path"] for r in mfm_rows}
    assert train_paths.isdisjoint(val_paths), "Train/val overlap detected!"
    assert train_paths.isdisjoint(test_paths), "Train/test overlap detected!"
    assert val_paths.isdisjoint(test_paths), "Val/test overlap detected!"
    assert mfm_paths.isdisjoint(val_paths) and mfm_paths.isdisjoint(test_paths), "MFM leakage into val/test!"
    assert all(int(r["label"]) == 0 for r in mfm_rows), "Fake image found in MFM pretraining split!"

    write_csv(csv_dir / "train.csv", train_rows)
    write_csv(csv_dir / "val.csv", val_rows)
    write_csv(csv_dir / "test.csv", test_rows)
    write_csv(csv_dir / "mfm_train.csv", mfm_rows)

    print(
        f"Splits written to {csv_dir}:\n"
        f"  train.csv     : {len(train_rows)} (real={sum(r['label']==0 for r in train_rows)}, fake={sum(r['label']==1 for r in train_rows)})\n"
        f"  val.csv       : {len(val_rows)} (real={sum(r['label']==0 for r in val_rows)}, fake={sum(r['label']==1 for r in val_rows)})\n"
        f"  test.csv      : {len(test_rows)} (real={sum(r['label']==0 for r in test_rows)}, fake={sum(r['label']==1 for r in test_rows)})\n"
        f"  mfm_train.csv : {len(mfm_rows)} (reals only; imagenet32={cfg.data.use_imagenet32})"
    )


if __name__ == "__main__":
    main()
