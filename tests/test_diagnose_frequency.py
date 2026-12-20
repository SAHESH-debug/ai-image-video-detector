"""Unit tests for scripts/diagnose_frequency.py (Step 1 of 64x64 real-world fix)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.diagnose_frequency import (
    evaluate_frequency_conditions,
    load_center_resized_tensor,
    plot_group_histograms,
    similarity_feature_names,
)
from spai_mini.config import load_config
from spai_mini.heads import build_spai_detector


def test_load_center_resized_and_frequency_conditions(tmp_path: Path) -> None:
    """Verify center square crop + bicubic resize and all 6 frequency conditions + histogram save."""
    # Non-square synthetic image (120 x 80) -> center-cropped 80 x 80 -> 32 x 32
    arr = np.random.default_rng(0).integers(0, 256, size=(80, 120, 3), dtype=np.uint8)
    img_path = tmp_path / "wide.jpg"
    Image.fromarray(arr, mode="RGB").save(img_path, format="JPEG", quality=90)

    t = load_center_resized_tensor(img_path, size=32)
    assert t.shape == (3, 32, 32)
    assert t.dtype == torch.float32
    assert 0.0 <= float(t.min()) <= float(t.max()) <= 1.0

    cfg = load_config("configs/detector_clean.yaml", overrides=["train.random_backbone=true"])
    det = build_spai_detector(cfg, load_backbone_weights=False)
    batch = torch.stack([t, t], dim=0)

    res = evaluate_frequency_conditions(det, batch, r0_detector=cfg.model.r0, device=torch.device("cpu"))
    expected_conds = {"orig", "low_0.9N", "low_0.6N", "low_0.4N", "high_0.4N", "high_0.6N"}
    assert set(res.keys()) == expected_conds
    for c in expected_conds:
        assert res[c]["probs"].shape == (2,)
        assert res[c]["s"].shape == (2, 18)

    assert len(similarity_feature_names(6)) == 18

    fig_path = tmp_path / "hist.png"
    plot_group_histograms({"cifake_real": res}, fig_path, "test_detector")
    assert fig_path.exists()
