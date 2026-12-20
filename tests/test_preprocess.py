"""Unit tests for spai_mini/preprocess.py (Step 3)."""

from __future__ import annotations

import logging
import random

import numpy as np
import torch
from PIL import Image

from spai_mini.preprocess import (
    apply_h264_single_frame,
    degrade_stage,
    native_crops,
    reencode_stage,
    resize_whole,
    to_64,
    to_tensor64,
)


def _synthetic_gradient_image(w: int = 192, h: int = 160, seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_native_crops_exact_size_unscaled_and_deterministic() -> None:
    img = _synthetic_gradient_image(192, 160, seed=11)
    src_arr = np.asarray(img)

    crops1, boxes1 = native_crops(
        img, n=4, size=64, rng=random.Random(1234), mode="random", return_boxes=True
    )
    crops2, boxes2 = native_crops(
        img, n=4, size=64, rng=random.Random(1234), mode="random", return_boxes=True
    )

    assert len(crops1) == 4
    assert boxes1 == boxes2
    for c1, c2, (x0, y0, x1, y1) in zip(crops1, crops2, boxes1):
        assert c1.size == (64, 64)
        assert (x1 - x0, y1 - y0) == (64, 64)
        a1 = np.asarray(c1)
        a2 = np.asarray(c2)
        # Pixel values must equal an unscaled slice of source bit-for-bit.
        assert np.array_equal(a1, a2)
        assert np.array_equal(a1, src_arr[y0:y1, x0:x1])


def test_native_crops_texture_prefers_textured_region_and_upscales_tiny(caplog) -> None:
    # Left half flat constant, right half high-frequency checkerboard
    arr = np.full((128, 256, 3), 128, dtype=np.uint8)
    grid = ((np.arange(128)[:, None] + np.arange(128)[None, :]) % 2) * 200 + 20
    arr[:, 128:, :] = grid[:, :, None].astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    crops, boxes = native_crops(
        img, n=3, size=64, rng=np.random.default_rng(99), mode="texture", return_boxes=True
    )
    assert len(crops) == 3
    for box in boxes:
        # Center of selected textured crop should lie in the textured right half (x >= 128)
        cx = 0.5 * (box[0] + box[2])
        assert cx >= 128.0

    # Short-side < 64 upscaling logs clearly and outputs exact 64x64
    tiny = _synthetic_gradient_image(48, 72, seed=5)
    with caplog.at_level(logging.INFO):
        tiny_crops = native_crops(tiny, n=2, size=64, rng=random.Random(1), mode="texture")
    assert all(c.size == (64, 64) for c in tiny_crops)
    assert any("upscaling" in rec.message.lower() for rec in caplog.records)


def test_reencode_and_h264_odd_dimensions() -> None:
    odd_img = _synthetic_gradient_image(129, 97, seed=3)
    rec = apply_h264_single_frame(odd_img, crf=26)
    assert rec.size == (129, 97)
    assert rec.mode == "RGB"

    # Trigger JPEG, H264, and passthrough branches deterministically
    j = reencode_stage(odd_img, rng=random.Random(2), p_jpeg=1.0, p_h264=0.0)
    h = reencode_stage(odd_img, rng=random.Random(2), p_jpeg=0.0, p_h264=1.0)
    pas = reencode_stage(odd_img, rng=random.Random(2), p_jpeg=0.0, p_h264=0.0)
    assert j.size == h.size == pas.size == (129, 97)
    assert np.array_equal(np.asarray(pas), np.asarray(odd_img))


def test_label_independence_and_identical_outputs_same_seed() -> None:
    # Real and Fake records with identical pixels & same RNG seed must produce bit-identical tensors.
    shared_img = _synthetic_gradient_image(160, 144, seed=42)
    records = [
        {"image": shared_img.copy(), "label": 0},
        {"image": shared_img.copy(), "label": 1},
    ]

    outputs: list[torch.Tensor] = []
    for rec in records:
        rng = np.random.default_rng(2025)
        out = to_64(
            rec["image"],
            rng=rng,
            size=64,
            crop_mode="native",
            train=True,
            apply_reencode=True,
            apply_degrade=True,
        )
        assert out.shape == (3, 64, 64)
        assert out.dtype == torch.float32
        assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
        outputs.append(out)

    assert torch.equal(outputs[0], outputs[1])


def test_degrade_resize_and_to_tensor64() -> None:
    img = _synthetic_gradient_image(150, 100, seed=19)
    t = to_tensor64(resize_whole(img, size=64, rng=random.Random(5), train=False), size=64)
    t2 = to_tensor64(resize_whole(img, size=64, rng=random.Random(99), train=False), size=64)
    assert torch.equal(t, t2)  # Eval mode is strictly deterministic regardless of seed

    t_train = to_tensor64(resize_whole(img, size=64, rng=random.Random(5), train=True), size=64)
    assert t_train.shape == (3, 64, 64)

    t_deg1 = degrade_stage(t.clone(), rng=random.Random(77), blur_p=1.0, sharpen_p=1.0)
    t_deg2 = degrade_stage(t.clone(), rng=random.Random(77), blur_p=1.0, sharpen_p=1.0)
    assert torch.equal(t_deg1, t_deg2)
    assert not torch.equal(t_deg1, t)
