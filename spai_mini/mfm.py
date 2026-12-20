"""Masked Frequency Modeling (MFM) for self-supervised TinyViT pretraining (Stage B1).

Reference:
    Xie et al. (2022), "Masked Frequency Modeling for Self-Supervised Visual Pre-Training".
    Given real image x, a random radial low-pass or high-pass mask M keeps partial spectrum
    x_c = filter_image(x, M). TinyViT encodes x_c, a SimMIM-style linear head reconstructs x_hat,
    and loss is computed in the 2D DFT domain strictly on the masked (removed) frequencies (1 - M).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from spai_mini.config import Config
from spai_mini.fft_utils import fft2c, filter_image, low_pass_mask
from spai_mini.layers import ManualLinear
from spai_mini.vit_tiny import TinyViT, build_tiny_vit


def sample_frequency_masks(
    batch_size: int,
    height: int,
    width: int,
    r_min: float = 4.0,
    r_max: float = 12.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample per-image kept-frequency masks M in {0, 1}^{B x 1 x H x W}.

    Each image independently chooses low-pass or high-pass (p=0.5 each) and
    radius r ~ Uniform[r_min, r_max].
    """
    radii = torch.empty(batch_size, device=device, dtype=torch.float32).uniform_(
        float(r_min), float(r_max)
    )
    m_low = low_pass_mask(height, width, radii, device=device, dtype=torch.float32)
    keep_low = (torch.rand(batch_size, device=device) < 0.5).view(batch_size, 1, 1, 1)
    return torch.where(keep_low, m_low, 1.0 - m_low)


def unpatchify(
    patch_pixels: torch.Tensor,
    patch_size: int,
    img_size: int,
    channels: int = 3,
) -> torch.Tensor:
    """Fold per-token pixel predictions (B, N, P*P*C) back into (B, C, H, W)."""
    grid = img_size // patch_size
    b, n, dim = patch_pixels.shape
    if n != grid * grid or dim != channels * patch_size * patch_size:
        raise ValueError(
            f"Expected shape ({b}, {grid * grid}, {channels * patch_size * patch_size}), got {patch_pixels.shape}"
        )
    x = patch_pixels.view(b, grid, grid, channels, patch_size, patch_size)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.view(b, channels, img_size, img_size)


class MFMModel(nn.Module):
    """TinyViT encoder + lightweight SimMIM-style linear frequency-reconstruction decoder."""

    def __init__(self, encoder: TinyViT) -> None:
        super().__init__()
        self.encoder = encoder
        patch_dim = encoder.patch_embed.patch_size ** 2 * 3
        self.decoder = ManualLinear(encoder.embed_dim, patch_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        r_min: float | None = None,
        r_max: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Corrupt x with frequency mask M and predict reconstructed image x_hat.

        If r_min / r_max are omitted, they scale automatically to [0.25, 0.75] * Nyquist.
        Returns:
            (x_hat, x_corrupted, mask_kept)
        """
        b, _, h, w = x.shape
        nyquist = min(h, w) / 2.0
        eff_r_min = 0.25 * nyquist if r_min is None else float(r_min)
        eff_r_max = 0.75 * nyquist if r_max is None else float(r_max)
        if mask is None:
            mask = sample_frequency_masks(
                b, h, w, r_min=eff_r_min, r_max=eff_r_max, device=x.device
            )
        x_corrupted = filter_image(x, mask)
        tokens = self.encoder.forward_tokens(x_corrupted.to(dtype=x.dtype))
        pred_patches = self.decoder(tokens)
        x_hat = unpatchify(
            pred_patches,
            patch_size=self.encoder.patch_embed.patch_size,
            img_size=h,
            channels=3,
        )
        return x_hat, x_corrupted, mask


def mfm_frequency_loss(
    x_hat: torch.Tensor,
    x_target: torch.Tensor,
    mask_kept: torch.Tensor,
    pixel_l1_weight: float = 0.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute MFM loss on masked (removed) frequencies (1 - M) plus optional pixel L1.

    Formula:
        L_freq = mean( |FFT(x_hat) - FFT(x)| * (1 - M) )
        L_total = L_freq + lambda_l1 * mean( |x_hat - x| )
    Uses sqrt(Re^2 + Im^2 + eps) for AMP-safe gradients near zero.
    """
    diff_fft = fft2c(x_hat) - fft2c(x_target)
    mag_diff = torch.sqrt(diff_fft.real.pow(2) + diff_fft.imag.pow(2) + eps)
    removed_mask = (1.0 - mask_kept).to(device=mag_diff.device, dtype=mag_diff.dtype)
    # Normalize over masked frequency elements (avoid dividing by zero if mask is all 1s)
    denom = removed_mask.sum() * mag_diff.shape[1] + eps
    freq_loss = (mag_diff * removed_mask).sum() / denom

    l1_loss = torch.abs(x_hat.float() - x_target.float()).mean()
    total_loss = freq_loss + float(pixel_l1_weight) * l1_loss
    return total_loss, freq_loss, l1_loss


def build_mfm_model(cfg: Config) -> MFMModel:
    """Construct MFMModel from Config."""
    encoder = build_tiny_vit(cfg)
    return MFMModel(encoder)
