"""Unit tests for scripts/shortcut_gate.py (Section 3.14)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spai_mini.fft_utils import gaussian_blur_dft
from scripts.shortcut_gate import evaluate_shortcut_gate, main as shortcut_gate_main


def _write_synthetic_bank(bank_dir: Path, crops_u8: np.ndarray, meta_df: pd.DataFrame) -> None:
    bank_dir.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(bank_dir / "crops.dat", dtype=np.uint8, mode="w+", shape=crops_u8.shape)
    mm[:] = crops_u8
    mm.flush()
    del mm
    meta_df.to_csv(bank_dir / "meta.csv", index=False)
    info = {
        "memmap_file": "crops.dat",
        "dtype": "uint8",
        "shape": list(crops_u8.shape),
        "size": int(crops_u8.shape[1]),
        "crop_mode": "native",
    }
    (bank_dir / "bank_info.json").write_text(json.dumps(info), encoding="utf-8")


def _make_textured_crop(rng: np.random.Generator, size: int = 64) -> np.ndarray:
    base = rng.normal(128.0, 28.0, size=(size, size, 3))
    return np.clip(base, 0, 255).astype(np.uint8)


def _blur_batch_u8(crops_u8: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    t = torch.from_numpy(crops_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    b = gaussian_blur_dft(t, sigma=sigma).permute(0, 2, 3, 1).numpy()
    return np.clip(np.round(b * 255.0), 0, 255).astype(np.uint8)


def _build_meta(n_each: int = 60) -> pd.DataFrame:
    rows = []
    idx = 0
    for lbl, src, gen in ((0, "real_src", "real"), (1, "fake_src", "fake_gen")):
        for i in range(n_each):
            rows.append(
                {
                    "bank_index": idx,
                    "path": f"img_{lbl}_{i}.jpg",
                    "label": lbl,
                    "domain": "faces",
                    "source": src,
                    "generator": gen,
                    "split": "train",
                    "orig_w": 256,
                    "orig_h": 256,
                    "upscaled": 0,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def test_shortcut_gate_fails_on_blurred_fakes_and_passes_when_matched(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n_each = 60
    reals = np.stack([_make_textured_crop(rng) for _ in range(n_each)], axis=0)
    fakes_raw = np.stack([_make_textured_crop(rng) for _ in range(n_each)], axis=0)
    fakes_blur = _blur_batch_u8(fakes_raw, sigma=1.6)

    meta_df = _build_meta(n_each=n_each)

    # 1. Asymmetric blur on fakes only -> MUST FAIL gate (sym_auc > 0.65, non-zero exit)
    bad_dir = tmp_path / "bank_bad"
    _write_synthetic_bank(bad_dir, np.concatenate([reals, fakes_blur], axis=0), meta_df)
    res_bad = evaluate_shortcut_gate(
        np.concatenate([reals, fakes_blur], axis=0),
        meta_df,
        threshold=0.65,
    )
    assert res_bad["passed"] is False
    assert res_bad["max_pair_auc"] > 0.90
    assert any(f["feature"] in ("hf_energy_ratio", "laplacian_var") for f in res_bad["failing_pairs"])

    exit_bad = shortcut_gate_main(
        [
            "--bank-dir",
            str(bad_dir),
            "--report",
            str(tmp_path / "bad_report.md"),
            "--no-figures",
        ]
    )
    assert exit_bad == 1

    # 2. Equal blur applied to BOTH classes -> MUST PASS gate (sym_auc <= 0.65, zero exit)
    reals_blur = _blur_batch_u8(reals, sigma=1.6)
    good_dir = tmp_path / "bank_good"
    _write_synthetic_bank(good_dir, np.concatenate([reals_blur, fakes_blur], axis=0), meta_df)
    exit_good = shortcut_gate_main(
        [
            "--bank-dir",
            str(good_dir),
            "--report",
            str(tmp_path / "good_report.md"),
            "--fig-dir",
            str(tmp_path / "figs"),
        ]
    )
    assert exit_good == 0
    assert (tmp_path / "figs" / "v2_bank_mean_spectra.png").exists()
    assert (tmp_path / "figs" / "v2_bank_radial_spectra.png").exists()
