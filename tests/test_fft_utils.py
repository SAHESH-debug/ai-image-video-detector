"""Stage 2 mathematical unit tests and Step 1 built-in parity oracle for spai_mini.fft_utils."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from spai_mini.config import load_config
from spai_mini.fft_utils import (
    dft2,
    dft_matrix,
    fft1d,
    fft2_manual,
    fft2c,
    fftshift_manual,
    filter_image,
    high_pass_mask,
    idft2,
    ifft2c,
    ifftshift_manual,
    log_magnitude_spectrum,
    low_pass_mask,
    radial_distance,
)
from spai_mini.heads import build_spai_detector
from spai_mini.utils import load_checkpoint, setup_amp


def test_masks_complementary_and_geometry() -> None:
    """Masks must be binary, complementary (M_low + M_high == 1), and match 32x32 geometry."""
    dist = radial_distance(32, 32)
    assert dist[16, 16] == pytest.approx(0.0)
    assert dist[0, 0] == pytest.approx(math.sqrt(16**2 + 16**2), rel=1e-5)

    for r in (4.0, 8.0, 12.0):
        m_low = low_pass_mask(32, 32, r)
        m_high = high_pass_mask(32, 32, r)
        assert m_low.shape == (32, 32)
        assert torch.all((m_low == 0.0) | (m_low == 1.0))
        assert torch.allclose(m_low + m_high, torch.ones_like(m_low))
        assert torch.all(m_low * m_high == 0.0)

    # Batch tensor radii support for MFM pretraining
    radii = torch.tensor([4.0, 8.0, 12.0])
    m_batch = low_pass_mask(32, 32, radii)
    assert m_batch.shape == (3, 1, 32, 32)


def test_low_plus_high_equals_original() -> None:
    """Linearity of DFT requires filter(x, M_low) + filter(x, M_high) == x within 1e-5."""
    torch.manual_seed(42)
    x = torch.rand(4, 3, 32, 32)
    m_low = low_pass_mask(32, 32, r=8.0)
    m_high = high_pass_mask(32, 32, r=8.0)
    x_low = filter_image(x, m_low)
    x_high = filter_image(x, m_high)
    max_err = float((x_low + x_high - x).abs().max())
    assert max_err < 1e-5

    # Also verify bfloat16 input works cleanly (RTX 4060 AMP compatibility)
    x_bf16 = x.to(torch.bfloat16)
    recon = filter_image(x_bf16, m_low) + filter_image(x_bf16, m_high)
    assert recon.dtype == torch.float32
    assert float((recon - x_bf16.float()).abs().max()) < 1e-3


def test_parsevals_theorem() -> None:
    """Parseval's theorem: sum |x|^2 == (1 / (H*W)) sum |fft2c(x)|^2."""
    torch.manual_seed(7)
    x = torch.randn(2, 3, 32, 32)
    X = fft2c(x)
    spatial_energy = (x**2).sum(dim=(-2, -1))
    freq_energy = (X.abs() ** 2).sum(dim=(-2, -1)) / (32 * 32)
    assert torch.allclose(spatial_energy, freq_energy, rtol=1e-5, atol=1e-5)


def test_pure_sinusoid_peaks() -> None:
    """A 2D cosine at integer frequency (ky, kx) peaks at (16 +/- ky, 16 +/- kx)."""
    h, w = 32, 32
    ky, kx = 3, 5
    y = torch.arange(h, dtype=torch.float32).view(h, 1)
    x = torch.arange(w, dtype=torch.float32).view(1, w)
    img = torch.cos(2.0 * math.pi * (ky * y / h + kx * x / w))

    mag = fft2c(img).abs()
    expected_mag = 0.5 * h * w
    assert mag[16 + ky, 16 + kx] == pytest.approx(expected_mag, rel=1e-4)
    assert mag[16 - ky, 16 - kx] == pytest.approx(expected_mag, rel=1e-4)

    # All other bins should be ~0
    mag_masked = mag.clone()
    mag_masked[16 + ky, 16 + kx] = 0.0
    mag_masked[16 - ky, 16 - kx] = 0.0
    assert float(mag_masked.max()) < 1e-3

    # Also smoke-test log_magnitude_spectrum
    log_mag = log_magnitude_spectrum(img)
    assert log_mag.shape == (h, w)
    assert float(log_mag.min()) >= 0.0


def test_filtering_equals_circular_convolution_and_circulant_matrix() -> None:
    """Frequency-domain masking equals 2D circular convolution (doubly block-circulant matrix)."""
    # 1. Explicit 2D circular convolution check at 32x32
    torch.manual_seed(0)
    x = torch.randn(32, 32)
    mask = low_pass_mask(32, 32, r=6.0)
    x_freq_filt = filter_image(x, mask)

    # Spatial kernel h = Re(ifft2(ifftshift(mask)))
    h_kernel = torch.fft.ifft2(torch.fft.ifftshift(mask)).real
    # Explicit 2D circular convolution: (x * h)[y, x] = sum_{dy, dx} x[(y - dy)%H, (x - dx)%W] h[dy, dx]
    x_circ = torch.zeros_like(x)
    for dy in range(32):
        for dx in range(32):
            x_circ = x_circ + h_kernel[dy, dx] * torch.roll(x, shifts=(dy, dx), dims=(0, 1))
    assert torch.allclose(x_freq_filt, x_circ, atol=1e-4, rtol=1e-4)

    # 2. Explicit doubly block-circulant matrix C_h @ vec(x) check on 8x8 grid (Linear Algebra-4)
    n = 8
    x_small = torch.randn(n, n)
    m_small = low_pass_mask(n, n, r=2.5)
    h_small = torch.fft.ifft2(torch.fft.ifftshift(m_small)).real

    N2 = n * n
    C = torch.zeros(N2, N2, dtype=torch.float32)
    for y_out in range(n):
        for x_out in range(n):
            row = y_out * n + x_out
            for y_in in range(n):
                for x_in in range(n):
                    col = y_in * n + x_in
                    C[row, col] = h_small[(y_out - y_in) % n, (x_out - x_in) % n]

    y_circulant = (C @ x_small.reshape(-1)).reshape(n, n)
    y_fft = filter_image(x_small, m_small)
    assert torch.allclose(y_fft, y_circulant, atol=1e-5, rtol=1e-5)


def test_parity_dft_and_cooley_tukey_vs_builtin() -> None:
    """Parity test (Step 1): manual DFT matrix, Cooley-Tukey FFT, and shifts vs torch.fft oracle."""
    torch.manual_seed(42)
    x = torch.randn(8, 3, 32, 32, dtype=torch.float32)

    # 1. DFT matrix property: (1/N) F* F == I and entrywise (k*n)%N formula
    f32 = dft_matrix(32, device="cpu")
    assert torch.allclose((f32.conj() @ f32) / 32.0, torch.eye(32, dtype=torch.complex64), atol=1e-5)

    # 2. Uncentered dft2 / idft2 & Cooley-Tukey fft1d / fft2_manual vs torch.fft
    ref_fft2 = torch.fft.fft2(x, dim=(-2, -1))
    assert float((dft2(x) - ref_fft2).abs().max()) <= 1e-4
    assert float((fft2_manual(x) - ref_fft2).abs().max()) <= 1e-4

    ref_fft1d = torch.fft.fft(x, dim=-1)
    assert float((fft1d(x) - ref_fft1d).abs().max()) <= 1e-4

    ref_ifft2 = torch.fft.ifft2(ref_fft2, dim=(-2, -1))
    assert float((idft2(dft2(x)) - ref_ifft2).abs().max()) <= 1e-4

    # 3. fftshift / ifftshift parity on even (32) and odd (31) sizes
    for sz in (32, 31):
        t = torch.randn(2, sz, sz)
        assert torch.equal(fftshift_manual(t), torch.fft.fftshift(t, dim=(-2, -1)))
        assert torch.equal(ifftshift_manual(t), torch.fft.ifftshift(t, dim=(-2, -1)))

    # 4. Centered fft2c / ifft2c / filter_image vs torch.fft
    ref_fft2c = torch.fft.fftshift(torch.fft.fft2(x, dim=(-2, -1)), dim=(-2, -1))
    assert float((fft2c(x) - ref_fft2c).abs().max()) <= 1e-4
    m_low = low_pass_mask(32, 32, r=8.0)
    ref_filt = torch.fft.ifft2(torch.fft.ifftshift(ref_fft2c * m_low, dim=(-2, -1)), dim=(-2, -1)).real
    assert float((filter_image(x, m_low) - ref_filt).abs().max()) <= 1e-4

    # 5. numpy.fft parity for 32x32 RGB input (shortcut_check replacement)
    arr_np = np.random.default_rng(7).random((32, 32, 3), dtype=np.float32)
    ref_np = np.fft.fftshift(np.fft.fft2(arr_np, axes=(0, 1)), axes=(0, 1))
    man_np = fft2c(torch.from_numpy(arr_np).permute(2, 0, 1)).permute(1, 2, 0).numpy()
    assert float(np.max(np.abs(man_np - ref_np))) <= 1e-4

    # 6. Rule 4: bfloat16 under CUDA autocast + autograd gradient flow
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_ctx, _ = setup_amp(device, "bfloat16")
    x_grad = torch.rand(4, 3, 32, 32, device=device, requires_grad=True)
    m_dev = low_pass_mask(32, 32, r=8.0, device=device)
    with amp_ctx():
        filt = filter_image(x_grad, m_dev)
        loss = (filt ** 2).mean()
    assert filt.dtype == torch.float32
    loss.backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()


def test_checkpoint_256_real_images_fft_parity() -> None:
    """Rule 2 check: loaded checkpoints give <= 1e-4 diff on 256 real test images vs torch.fft."""
    test_csv = Path("data/csv/test.csv")
    if not test_csv.exists():
        pytest.skip("CIFAKE data/csv/test.csv not present")

    rows = []
    with test_csv.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["label"]) == 0:
                rows.append(r)
            if len(rows) == 256:
                break
    assert len(rows) == 256

    imgs = []
    for r in rows:
        with Image.open(Path(".") / r["path"]) as im:
            imgs.append(TF.to_tensor(im.convert("RGB")))
    x_cpu = torch.stack(imgs, dim=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = x_cpu.to(device)

    for name, cfg_path, ckpt_path in [
        ("detector_clean", "configs/detector_clean.yaml", "weights/detector_clean_best.pt"),
        ("detector_robust", "configs/detector_robust.yaml", "weights/detector_robust_best.pt"),
    ]:
        if not Path(ckpt_path).exists():
            pytest.skip(f"Checkpoint {ckpt_path} not present")
        cfg = load_config(cfg_path)
        det = build_spai_detector(cfg, load_backbone_weights=False).to(device)
        load_checkpoint(ckpt_path, det, map_location=device, strict=True)
        det.eval()

        m_low = low_pass_mask(32, 32, r=cfg.model.r0, device=device)
        m_high = high_pass_mask(32, 32, r=cfg.model.r0, device=device)

        def _run_old_builtin(x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            x_f = x_in.float()
            spec_old = torch.fft.fftshift(torch.fft.fft2(x_f, dim=(-2, -1)), dim=(-2, -1))
            x_low_old = torch.fft.ifft2(torch.fft.ifftshift(spec_old * m_low, dim=(-2, -1)), dim=(-2, -1)).real.to(x_in.dtype)
            x_high_old = torch.fft.ifft2(torch.fft.ifftshift(spec_old * m_high, dim=(-2, -1)), dim=(-2, -1)).real.to(x_in.dtype)
            _, layers_old = det.backbone(torch.cat([x_in, x_low_old, x_high_old], dim=0), return_layers=True)
            sims_old = []
            f_last_old = None
            b = x_in.shape[0]
            for h_l in layers_old:
                pooled = h_l[:, 1:, :].mean(dim=1).float()
                fo, fl, fh = pooled[:b], pooled[b : 2 * b], pooled[2 * b :]
                sims_old.extend([
                    torch.nn.functional.cosine_similarity(fo, fl, dim=-1, eps=1e-8),
                    torch.nn.functional.cosine_similarity(fo, fh, dim=-1, eps=1e-8),
                    torch.nn.functional.cosine_similarity(fl, fh, dim=-1, eps=1e-8),
                ])
                f_last_old = fo
            logits_old = det.head(torch.stack(sims_old, dim=-1), f_last_old)
            return logits_old, torch.sigmoid(logits_old.float()), x_low_old, x_high_old

        with torch.no_grad():
            # 1. Exact float32 parity (no bf16 ULP rounding noise)
            logits_new = det(x)
            probs_new = torch.sigmoid(logits_new.float())
            logits_old, probs_old, x_low_old, x_high_old = _run_old_builtin(x)
            x_low_new = filter_image(x, m_low)
            x_high_new = filter_image(x, m_high)
            filt_diff = max(
                float((x_low_new - x_low_old).abs().max()),
                float((x_high_new - x_high_old).abs().max()),
            )
            logit_diff_f32 = float((logits_new.float() - logits_old.float()).abs().max())
            prob_diff_f32 = float((probs_new - probs_old).abs().max())

            # 2. bfloat16 autocast parity check (Rule 4)
            amp_ctx, _ = setup_amp(device, "bfloat16")
            with amp_ctx():
                logits_new_bf16 = det(x)
                probs_new_bf16 = torch.sigmoid(logits_new_bf16.float())
                logits_old_bf16, probs_old_bf16, _, _ = _run_old_builtin(x)
            logit_diff_bf16 = float((logits_new_bf16.float() - logits_old_bf16.float()).abs().max())
            prob_diff_bf16 = float((probs_new_bf16 - probs_old_bf16).abs().max())

        print(
            f"\n[{name} 256-real Step 1 parity] "
            f"filt_diff={filt_diff:.3e} | "
            f"fp32 logit_diff={logit_diff_f32:.3e}, prob_diff={prob_diff_f32:.3e} | "
            f"bf16 logit_diff={logit_diff_bf16:.3e}, prob_diff={prob_diff_bf16:.3e}"
        )
        assert filt_diff <= 1e-4
        assert logit_diff_f32 <= 1e-4
        assert prob_diff_f32 <= 1e-4


def test_fft_timing_comparison_smoke() -> None:
    """Benchmark torch.fft.fft2 vs matrix dft2 vs recursive Cooley-Tukey fft2_manual."""
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(256, 3, 32, 32, device=device)

    # Warmup
    _ = torch.fft.fft2(x, dim=(-2, -1))
    _ = dft2(x)
    _ = fft2_manual(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = torch.fft.fft2(x, dim=(-2, -1))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_builtin = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = dft2(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_dft = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fft2_manual(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_cooley = (time.perf_counter() - t0) / iters

    print(
        f"\n[Timing (256, 3, 32, 32) on {device}] "
        f"torch.fft.fft2={t_builtin*1e3:.3f}ms | matrix dft2={t_dft*1e3:.3f}ms | Cooley-Tukey fft2_manual={t_cooley*1e3:.3f}ms"
    )
    assert float((dft2(x) - fft2_manual(x)).abs().max()) <= 1e-4
