"""Stage 4 unit tests for MFM model, masking, unpatchify alignment, and frequency loss."""

from __future__ import annotations

import torch

from spai_mini.config import load_config
from spai_mini.fft_utils import fft2c
from spai_mini.mfm import (
    MFMModel,
    build_mfm_model,
    mfm_frequency_loss,
    sample_frequency_masks,
    unpatchify,
)


def test_unpatchify_spatial_alignment() -> None:
    """Verify unpatchify preserves exact (gh, gw) patch placement."""
    b, c, h, w, p = 2, 3, 32, 32, 4
    img = torch.arange(b * c * h * w, dtype=torch.float32).view(b, c, h, w)
    # Extract patches matching Conv2d(stride=4) grid order
    patches = img.unfold(2, p, p).unfold(3, p, p)  # (B, C, 8, 8, 4, 4)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(b, 64, c * p * p)
    recon = unpatchify(patches, patch_size=p, img_size=h, channels=c)
    assert torch.equal(recon, img)


def test_mfm_forward_and_masked_loss() -> None:
    """Verify MFM loss ignores kept frequencies and backpropagates cleanly under bf16."""
    cfg = load_config("configs/mfm_pretrain.yaml")
    model = build_mfm_model(cfg)
    assert isinstance(model, MFMModel)

    x = torch.rand(4, 3, 32, 32)
    mask = sample_frequency_masks(4, 32, 32, r_min=4.0, r_max=12.0)
    assert mask.shape == (4, 1, 32, 32)

    x_hat, x_c, m_out = model(x, mask=mask)
    assert x_hat.shape == (4, 3, 32, 32)
    assert x_c.shape == (4, 3, 32, 32)
    assert torch.equal(m_out, mask)

    # Loss computed only on masked frequencies (1 - M): changing kept frequencies in x_hat must not change freq_loss
    loss1, freq1, _ = mfm_frequency_loss(x_hat, x, mask, pixel_l1_weight=0.0)
    # Perturb x_hat only inside the kept mask M
    delta_freq = fft2c(torch.randn_like(x_hat)) * mask
    x_hat_perturbed = x_hat + torch.fft.ifft2(torch.fft.ifftshift(delta_freq, dim=(-2, -1)), dim=(-2, -1)).real
    _, freq2, _ = mfm_frequency_loss(x_hat_perturbed, x, mask, pixel_l1_weight=0.0)
    assert torch.allclose(freq1, freq2, atol=1e-4)

    loss1.backward()
    assert model.decoder.weight.grad is not None
    assert model.encoder.patch_embed.proj.weight.grad is not None


def test_mfm_64x64_reconstruction_and_gradients() -> None:
    """Verify 64x64 MFM forward reconstruction, [8, 24] masking, and gradients."""
    cfg = load_config("configs/v2_mfm_pretrain.yaml")
    model = build_mfm_model(cfg)
    assert model.encoder.patch_embed.num_patches == 256

    x = torch.rand(4, 3, 64, 64)
    mask = sample_frequency_masks(4, 64, 64, r_min=8.0, r_max=24.0)
    assert mask.shape == (4, 1, 64, 64)

    x_hat, x_c, m_out = model(x, mask=mask)
    assert x_hat.shape == (4, 3, 64, 64)
    assert x_c.shape == (4, 3, 64, 64)
    assert torch.equal(m_out, mask)

    loss, freq_loss, l1_loss = mfm_frequency_loss(x_hat, x, mask, pixel_l1_weight=0.1)
    assert torch.isfinite(loss) and torch.isfinite(freq_loss) and torch.isfinite(l1_loss)
    loss.backward()
    assert model.decoder.weight.grad is not None
    assert model.encoder.pos_embed.grad is not None


def test_mfm_bank_leakage_guard_refuses_fakes_and_non_train() -> None:
    """Verify MFM anti-leakage guard refuses label != 0 and split != 'train'."""
    import pandas as pd
    import pytest

    from scripts.mfm_pretrain import select_bank_mfm_indices, verify_reals_train_only

    good = pd.DataFrame(
        [
            {"bank_index": 0, "label": 0, "split": "train"},
            {"bank_index": 1, "label": 1, "split": "train"},
            {"bank_index": 2, "label": 0, "split": "val"},
            {"bank_index": 3, "label": 0, "split": "test"},
        ]
    )
    idxs = select_bank_mfm_indices(good, reals_only=True, require_split="train")
    assert idxs.tolist() == [0]

    with pytest.raises(ValueError, match="non-real"):
        verify_reals_train_only(good[good["split"] == "train"], split_col="split")
    with pytest.raises(ValueError, match="split != 'train'"):
        verify_reals_train_only(good[good["label"] == 0], split_col="split")
