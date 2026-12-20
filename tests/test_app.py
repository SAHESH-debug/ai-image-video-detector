"""Stage 8 tests for app.py Gradio inference, multi-crop overlays, warnings, and legacy comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib.figure
import matplotlib.pyplot as plt
import pytest
import numpy as np
from PIL import Image

from app import (
    analyze_image,
    classify_three_outcomes,
    create_demo,
    detect_low_evidence,
    get_detector_bundle,
)
from spai_mini.inference import predict_image_multicrop, uncertainty_band
from spai_mini.utils import setup_amp


def _make_textured_rgb(width: int, height: int, seed: int = 42) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.mark.skipif(not Path("weights/v2_detector_ft_best.pt").is_file(), reason="Requires local weights/v2_detector_ft_best.pt")
def test_analyze_image_v2_and_v1_variants_and_parity() -> None:
    """Verify both v2_native64 and v1_32px_legacy variants plus predict_image_multicrop parity."""
    img = _make_textured_rgb(256, 256, seed=11)

    for variant in ("v2_native64", "v1_32px_legacy", "detector_robust"):
        labels, md, fig_spec, fig_sim, fig_crops = analyze_image(img, variant=variant)
        assert set(labels.keys()) == {"Fake (AI-Generated)", "Real"}
        assert 0.0 <= labels["Fake (AI-Generated)"] <= 1.0
        assert abs(labels["Fake (AI-Generated)"] + labels["Real"] - 1.0) < 1e-6
        assert "AI score" in md
        assert any(tag in md for tag in ("Outcome: **Real**", "Outcome: **Uncertain**", "Outcome: **AI-generated**"))
        assert isinstance(fig_spec, matplotlib.figure.Figure)
        assert isinstance(fig_sim, matplotlib.figure.Figure)
        assert isinstance(fig_crops, matplotlib.figure.Figure)
        plt.close(fig_spec)
        plt.close(fig_sim)
        plt.close(fig_crops)

    # Exact parity with spai_mini.inference.predict_image_multicrop for default v2_native64
    detector, cfg, _ = get_detector_bundle("v2_native64")
    device = next(detector.parameters()).device
    amp_ctx_factory, _ = setup_amp(device, cfg.project.amp_dtype)
    ref = predict_image_multicrop(
        detector, img, cfg, device, amp_ctx_factory, seed=int(cfg.project.seed)
    )
    labels_v2, md_v2, f1, f2, f3 = analyze_image(img, variant="v2_native64")
    plt.close(f1)
    plt.close(f2)
    plt.close(f3)
    assert abs(labels_v2["Fake (AI-Generated)"] - ref["prob"]) < 1e-5
    assert f"({len(ref['crop_probs'])} crops)" in md_v2


@pytest.mark.skipif(not Path("weights/v2_detector_ft_best.pt").is_file(), reason="Requires local weights/v2_detector_ft_best.pt")
def test_v2_band_tracks_slider_and_ignores_old_checkpoint_bounds() -> None:
    _, cfg, meta = get_detector_bundle("v2_native64")
    threshold = meta["recommended_fpr5_threshold"]
    low, high = uncertainty_band(cfg, threshold)
    assert classify_three_outcomes(0.49, low, high) == "Real"
    assert classify_three_outcomes(threshold, low, high) == "Uncertain"
    assert classify_three_outcomes(0.55, low, high) == "AI-generated"
    assert classify_three_outcomes(low, low, high) == "Uncertain"
    assert classify_three_outcomes(high, low, high) == "Uncertain"
    _, md, *plots = analyze_image(_make_textured_rgb(128, 128), variant="v2_native64", threshold=0.45)
    assert "0.4400–0.4600" in md
    for plot in plots:
        plt.close(plot)


@pytest.mark.skipif(not Path("weights/v2_detector_ft_best.pt").is_file(), reason="Requires local weights/v2_detector_ft_best.pt")
def test_analyze_image_1920x1080_and_40x40_with_warnings() -> None:
    """Verify analyze_image handles synthetic 1920x1080 and 40x40 images without errors."""
    img_hd = _make_textured_rgb(1920, 1080, seed=101)
    assert detect_low_evidence(img_hd) == []
    for variant in ("v2_native64", "v1_32px_legacy"):
        labels, md, fig_spec, fig_sim, fig_crops = analyze_image(img_hd, variant=variant)
        assert 0.0 <= labels["Fake (AI-Generated)"] <= 1.0
        assert "Low evidence" not in md
        plt.close(fig_spec)
        plt.close(fig_sim)
        plt.close(fig_crops)

    img_tiny = _make_textured_rgb(40, 40, seed=202)
    labels_t, md_t, f1, f2, f3 = analyze_image(img_tiny, variant="v2_native64")
    assert 0.0 <= labels_t["Fake (AI-Generated)"] <= 1.0
    assert "Low evidence (small image)" in md_t
    plt.close(f1)
    plt.close(f2)
    plt.close(f3)

    # Synthetic flat / screenshot-like 1920x1080 image triggers low-evidence warning
    flat_arr = np.full((1080, 1920, 3), 245, dtype=np.uint8)
    flat_arr[80:140, 120:420] = 30
    img_screen = Image.fromarray(flat_arr, mode="RGB")
    labels_s, md_s, s1, s2, s3 = analyze_image(img_screen, variant="v2_native64")
    assert 0.0 <= labels_s["Fake (AI-Generated)"] <= 1.0
    assert "Low evidence (flat / screenshot-like regions)" in md_s
    plt.close(s1)
    plt.close(s2)
    plt.close(s3)


def test_realworld_sample_and_three_outcomes_and_demo() -> None:
    """Verify 3-way threshold outcomes, real photo check, and Gradio Blocks creation."""
    assert classify_three_outcomes(0.15, 0.3, 0.7) == "Real"
    assert classify_three_outcomes(0.50, 0.3, 0.7) == "Uncertain"
    assert classify_three_outcomes(0.85, 0.3, 0.7) == "AI-generated"

    yt_sample = Path("data/realworld/youtube_real/user_samples/youtube_01.jpg")
    if yt_sample.exists():
        with Image.open(yt_sample) as im:
            warns = detect_low_evidence(im.convert("RGB"))
        assert not any("flat / screenshot-like" in w for w in warns)

    demo = create_demo()
    assert demo is not None
