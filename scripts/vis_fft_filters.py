"""Visualize Stage 2 low-pass and high-pass spectral decomposition on CIFAKE samples."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import parse_config_args
from spai_mini.fft_utils import (
    filter_image,
    high_pass_mask,
    log_magnitude_spectrum,
    low_pass_mask,
)


def _norm_for_vis(t: torch.Tensor) -> torch.Tensor:
    """Shift-scale a filtered tensor (which may leave [0, 1]) solely for visualization."""
    t_min = t.min()
    t_max = t.max()
    return (t - t_min) / (t_max - t_min + 1e-8)


def main() -> None:
    cfg, _ = parse_config_args("Visualize low-pass and high-pass filtering on sample Real/Fake images")
    train_csv = Path(cfg.data.csv_dir) / "train.csv"
    with train_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    real_row = next(r for r in rows if int(r["label"]) == 0)
    fake_row = next(r for r in rows if int(r["label"]) == 1)

    r0 = float(cfg.model.r0)
    m_low = low_pass_mask(32, 32, r=r0)
    m_high = high_pass_mask(32, 32, r=r0)

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for row_idx, (title_prefix, row) in enumerate([("Real (0)", real_row), ("Fake (1)", fake_row)]):
        with Image.open(ROOT / row["path"]) as im:
            x = TF.to_tensor(im.convert("RGB"))  # 3 x 32 x 32 in [0, 1]

        x_low = filter_image(x, m_low)
        x_high = filter_image(x, m_high)
        spec_orig = log_magnitude_spectrum(x).mean(dim=0)
        spec_high = log_magnitude_spectrum(x_high).mean(dim=0)

        panels = [
            (f"{title_prefix}: Original", x.permute(1, 2, 0).numpy(), None),
            (f"Low-pass (r<={r0:g})", x_low.clamp(0.0, 1.0).permute(1, 2, 0).numpy(), None),
            (f"High-pass (r>{r0:g}, rescaled)", _norm_for_vis(x_high).permute(1, 2, 0).numpy(), None),
            ("Log-FFT (Original)", spec_orig.numpy(), "viridis"),
            ("Log-FFT (High-pass)", spec_high.numpy(), "viridis"),
        ]
        for col_idx, (title, data, cmap) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(data, cmap=cmap)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

    fig.suptitle(f"Stage 2 Spectral Decomposition (r0 = {r0:g}, unclipped filtering)", fontsize=12)
    fig.tight_layout()
    out_path = Path(cfg.project.results_dir) / "figures" / "stage2_low_high_pass.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved spectral decomposition figure to {out_path}")


if __name__ == "__main__":
    main()
