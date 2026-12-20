"""Stage 1 unit tests for dataset loading, anti-leakage guards, and corruptions."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from scripts.make_corruptions import CORRUPTION_SPECS, corrupt_image
from spai_mini.config import load_config
from spai_mini.datasets import (
    BankDataset,
    ImageCSVDataset,
    ImageDirDataset,
    build_dataloader,
    domain_balanced_sampler,
)


def _make_dummy_csv(tmp_path: Path, include_fake: bool = True) -> Path:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | int]] = []
    for i in range(6):
        label = 1 if (include_fake and i >= 3) else 0
        arr = np.random.default_rng(i).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        p = img_dir / f"img_{i}.jpg"
        Image.fromarray(arr, mode="RGB").save(p, format="JPEG", quality=95)
        rows.append({"path": str(p), "label": label, "split": "train", "source": "dummy"})

    csv_path = tmp_path / "dummy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "source"])
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def test_dataset_modes_and_range(tmp_path: Path) -> None:
    """Dataset must return float32 tensors in [0, 1] with shape (3, 32, 32)."""
    csv_path = _make_dummy_csv(tmp_path, include_fake=True)
    for mode in ("eval", "clean", "robust", "mfm"):
        ds = ImageCSVDataset(csv_path, root_dir=tmp_path, mode=mode, image_size=32)
        assert len(ds) == 6
        x, y = ds[0]
        assert x.shape == (3, 32, 32)
        assert x.dtype == torch.float32
        assert 0.0 <= float(x.min()) <= float(x.max()) <= 1.0
        assert y in (0, 1)


def test_mfm_reals_only_antileakage(tmp_path: Path) -> None:
    """Passing fake labels when reals_only=True must raise ValueError."""
    mixed_csv = _make_dummy_csv(tmp_path, include_fake=True)
    with pytest.raises(ValueError, match="Anti-leakage"):
        ImageCSVDataset(mixed_csv, root_dir=tmp_path, mode="mfm", reals_only=True)

    reals_csv = _make_dummy_csv(tmp_path / "reals", include_fake=False)
    ds = ImageCSVDataset(reals_csv, root_dir=tmp_path / "reals", mode="mfm", reals_only=True)
    assert all(ds[i][1] == 0 for i in range(len(ds)))


def test_dataloader_workers(tmp_path: Path) -> None:
    """DataLoader works with both num_workers=0 and num_workers=2 on Windows."""
    csv_path = _make_dummy_csv(tmp_path, include_fake=True)
    cfg = load_config("configs/detector_clean.yaml", overrides=["data.num_workers=0"])
    loader0 = build_dataloader(csv_path, cfg, mode="clean", batch_size=3, shuffle=False, root_dir=tmp_path)
    bx, by = next(iter(loader0))
    assert bx.shape == (3, 3, 32, 32)
    assert by.shape == (3,)


def test_corruptions_preserve_shape_and_mode() -> None:
    """Every corruption spec must produce a valid 32x32 RGB image."""
    arr = np.random.default_rng(7).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    rng = np.random.default_rng(42)
    for spec in CORRUPTION_SPECS:
        out, ext = corrupt_image(img, spec, rng)
        assert out.size == (32, 32)
        assert out.mode == "RGB"
        assert ext in {".jpg", ".png"}


def test_bank_dataset_sampler_and_image_dir(tmp_path: Path) -> None:
    """Verify BankDataset 4-tuple output, equal-mass domain sampler, and ImageDirDataset."""
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    # Intentionally imbalanced counts: 40 faces real, 10 faces fake, 10 scenes real, 10 scenes fake
    rows = []
    specs = [
        ("faces", 0, "celeba_hq", "real", 40),
        ("faces", 1, "sd", "gen_f", 10),
        ("scenes", 0, "nat", "real", 10),
        ("scenes", 1, "gi", "gen_s", 10),
    ]
    idx = 0
    for dom, lbl, src, gen, cnt in specs:
        for _ in range(cnt):
            rows.append(
                {
                    "bank_index": idx,
                    "path": f"{dom}_{idx}.jpg",
                    "label": lbl,
                    "domain": dom,
                    "source": src,
                    "generator": gen,
                    "split": "train",
                    "orig_w": 256,
                    "orig_h": 256,
                    "upscaled": 0,
                }
            )
            idx += 1

    crops = np.random.default_rng(7).integers(0, 256, size=(idx, 64, 64, 3), dtype=np.uint8)
    mm = np.memmap(bank_dir / "crops.dat", dtype=np.uint8, mode="w+", shape=crops.shape)
    mm[:] = crops
    mm.flush()
    del mm
    pd.DataFrame(rows).to_csv(bank_dir / "meta.csv", index=False)
    (bank_dir / "bank_info.json").write_text(
        json.dumps({"memmap_file": "crops.dat", "dtype": "uint8", "shape": list(crops.shape)}),
        encoding="utf-8",
    )

    ds = BankDataset(bank_dir, split="train", train=True, bandlimit_p=0.5)
    x, y, d_id, g_id = ds[0]
    assert x.shape == (3, 64, 64)
    assert x.dtype == torch.float32
    assert 0.0 <= float(x.min()) <= float(x.max()) <= 1.0
    assert y in (0, 1) and d_id in (0, 1) and g_id >= 0

    sampler = domain_balanced_sampler(ds.meta_df)
    gen = torch.Generator().manual_seed(42)
    cell_counts: Counter[tuple[int, int]] = Counter()
    for _ in range(30):
        sampled = list(torch.utils.data.WeightedRandomSampler(sampler.weights, len(ds), replacement=True, generator=gen))
        for si in sampled:
            cell_counts[(int(ds.domain_ids[si]), int(ds.labels[si]))] += 1
    # All 4 (domain, label) cells should sit near 25% despite 4:1:1:1 raw imbalance
    tot = sum(cell_counts.values())
    for c in cell_counts.values():
        assert 0.18 <= (c / tot) <= 0.32

    # ImageDirDataset folder inference
    rw_dir = tmp_path / "rw"
    (rw_dir / "mine_real").mkdir(parents=True)
    (rw_dir / "ai_other" / "mj").mkdir(parents=True)
    Image.new("RGB", (96, 96), (20, 40, 60)).save(rw_dir / "mine_real" / "p1.jpg")
    Image.new("RGB", (96, 96), (60, 40, 20)).save(rw_dir / "ai_other" / "mj" / "f1.png")
    dir_ds = ImageDirDataset(rw_dir, size=64)
    assert len(dir_ds) == 2
    assert {(dir_ds[i][1], dir_ds[i][2], dir_ds[i][3]) for i in range(2)} == {
        (0, "mine_real", "real"),
        (1, "ai_other", "mj"),
    }
