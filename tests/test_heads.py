"""Stage 5 unit tests for spectral heads, feature dims, and frozen-backbone gradient flow."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from spai_mini.config import load_config
from spai_mini.fft_utils import filter_image, high_pass_mask, low_pass_mask
from spai_mini.heads import (
    SPAIDetector,
    SpectralClassifierHead,
    build_spai_detector,
    extract_spectral_features,
    manual_cosine_similarity,
)
from spai_mini.utils import load_checkpoint
from spai_mini.vit_tiny import build_tiny_vit


def test_spectral_feature_dims() -> None:
    """extract_spectral_features returns s=(B, 18) and f_last=(B, 192)."""
    cfg = load_config("configs/detector_clean.yaml")
    vit = build_tiny_vit(cfg, drop_path=0.0)
    x = torch.rand(4, 3, 32, 32)
    s, f_last = extract_spectral_features(vit, x, r0=8.0, no_grad=True)
    assert s.shape == (4, 18)
    assert f_last.shape == (4, 192)
    assert torch.all((s >= -1.0001) & (s <= 1.0001))


def test_head_ablation_dimensions() -> None:
    """Verify head input dimensions for sim-only, ctx-only, and full (82 dims)."""
    s = torch.randn(3, 18)
    f_last = torch.randn(3, 192)

    h_full = SpectralClassifierHead(use_similarity=True, use_context=True)
    assert h_full.mlp[0].in_features == 82
    assert h_full(s, f_last).shape == (3,)

    h_sim = SpectralClassifierHead(use_similarity=True, use_context=False)
    assert h_sim.mlp[0].in_features == 18
    assert h_sim(s, f_last).shape == (3,)

    h_ctx = SpectralClassifierHead(use_similarity=False, use_context=True)
    assert h_ctx.mlp[0].in_features == 64
    assert h_ctx(s, f_last).shape == (3,)

    with pytest.raises(ValueError):
        SpectralClassifierHead(use_similarity=False, use_context=False)


def test_gradient_flows_only_to_head_when_frozen() -> None:
    """When backbone is frozen, gradients flow strictly to head and backbone stays in eval."""
    cfg = load_config("configs/detector_clean.yaml", overrides=["train.random_backbone=true"])
    detector = build_spai_detector(cfg, load_backbone_weights=False)
    assert isinstance(detector, SPAIDetector)

    detector.train()
    assert not detector.backbone.training
    assert detector.head.training

    for p in detector.backbone.parameters():
        assert not p.requires_grad
    for p in detector.head.parameters():
        assert p.requires_grad

    x = torch.rand(4, 3, 32, 32)
    logits = detector(x)
    assert logits.shape == (4,)
    logits.sum().backward()

    assert all(p.grad is None for p in detector.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in detector.head.parameters())


def test_partial_finetune_unfreezes_last_blocks() -> None:
    """Partial fine-tuning unfreezes only the last N transformer blocks."""
    cfg = load_config(
        "configs/detector_clean.yaml",
        overrides=["train.random_backbone=true", "train.partial_finetune=true", "train.finetune_blocks=2"],
    )
    detector = build_spai_detector(cfg, load_backbone_weights=False)
    detector.train()

    for idx, blk in enumerate(detector.backbone.blocks):
        expected = idx >= 4
        assert blk.training is expected
        assert all(p.requires_grad is expected for p in blk.parameters())
    assert not detector.backbone.norm.training
    assert all(not p.requires_grad for p in detector.backbone.norm.parameters())
    detector(torch.rand(2, 3, 32, 32)).sum().backward()
    assert all(p.grad is not None for p in detector.parameters() if p.requires_grad)
    assert all(not p.requires_grad for p in detector.backbone.patch_embed.parameters())


def test_manual_cosine_similarity_parity_and_gradients() -> None:
    """Parity test (Step 5): manual cosine similarity and gradients vs F.cosine_similarity oracle."""
    torch.manual_seed(42)
    a = torch.randn(32, 192, requires_grad=True)
    b = torch.randn(32, 192, requires_grad=True)

    c_man = manual_cosine_similarity(a, b, dim=-1, eps=1e-8)
    c_ref = F.cosine_similarity(a, b, dim=-1, eps=1e-8)
    assert float((c_man - c_ref).abs().max()) <= 1e-6

    g_man = torch.autograd.grad(c_man.sum(), (a, b), retain_graph=True)
    g_ref = torch.autograd.grad(c_ref.sum(), (a, b))
    assert max(float((gm - gr).abs().max()) for gm, gr in zip(g_man, g_ref)) <= 1e-5

    # Zero-vector stability: finite 0.0 without NaN
    zeros = torch.zeros(4, 192)
    out_zero = manual_cosine_similarity(zeros, zeros, dim=-1, eps=1e-8)
    assert torch.isfinite(out_zero).all()
    assert float(out_zero.abs().max()) == 0.0


def test_checkpoint_256_real_images_cosine_parity() -> None:
    """Rule 2 check: compare manual_cosine_similarity vs F.cosine_similarity on 256 real test images."""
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.stack([TF.to_tensor(Image.open(Path(".") / r["path"]).convert("RGB")) for r in rows], dim=0).to(device)

    for name, cfg_p, ckpt_p in [
        ("detector_clean", "configs/detector_clean.yaml", "weights/detector_clean_best.pt"),
        ("detector_robust", "configs/detector_robust.yaml", "weights/detector_robust_best.pt"),
    ]:
        if not Path(ckpt_p).exists():
            pytest.skip(f"Checkpoint {ckpt_p} not present")
        cfg = load_config(cfg_p)
        det = build_spai_detector(cfg, load_backbone_weights=False).to(device)
        load_checkpoint(ckpt_p, det, map_location=device, strict=True)
        det.eval()

        with torch.no_grad():
            s_man, f_last_man = extract_spectral_features(det.backbone, x, r0=cfg.model.r0, no_grad=True)
            logits_man = det.head(s_man, f_last_man)

            m_low = low_pass_mask(32, 32, r=cfg.model.r0, device=device)
            m_high = high_pass_mask(32, 32, r=cfg.model.r0, device=device)
            x_low = filter_image(x, m_low).to(dtype=x.dtype)
            x_high = filter_image(x, m_high).to(dtype=x.dtype)
            _, layers = det.backbone(torch.cat([x, x_low, x_high], dim=0), return_layers=True)
            b = x.shape[0]
            sims_ref = []
            f_last_ref = None
            for layer_hidden in layers:
                pooled = layer_hidden[:, 1:, :].mean(dim=1).float()
                fo, fl, fh = pooled[:b], pooled[b : 2 * b], pooled[2 * b :]
                sims_ref.extend([
                    F.cosine_similarity(fo, fl, dim=-1, eps=1e-8),
                    F.cosine_similarity(fo, fh, dim=-1, eps=1e-8),
                    F.cosine_similarity(fl, fh, dim=-1, eps=1e-8),
                ])
                f_last_ref = fo
            s_ref = torch.stack(sims_ref, dim=-1)
            logits_ref = det.head(s_ref, f_last_ref)

        sim_diff = float((s_man - s_ref).abs().max())
        logit_diff = float((logits_man - logits_ref).abs().max())
        prob_diff = float((torch.sigmoid(logits_man) - torch.sigmoid(logits_ref)).abs().max())
        print(
            f"\n[{name} 256-real Step 5 parity] "
            f"s_diff={sim_diff:.3e} | logit_diff={logit_diff:.3e} | prob_diff={prob_diff:.3e}"
        )
        assert sim_diff <= 1e-6
        assert logit_diff <= 1e-4
        assert prob_diff <= 1e-4


def test_per_patch_36dim_features_context_dropout_and_v2_frozen_grads() -> None:
    """Section 3.14: per-patch features (B, 36), cosine in [-1,1], std >= 0, whole-c dropout, frozen grads."""
    cfg = load_config("configs/v2_detector.yaml", overrides=["train.random_backbone=true"])
    det = build_spai_detector(cfg, load_backbone_weights=False)
    det.train()

    x = torch.rand(4, 3, 64, 64)
    s, f_last = extract_spectral_features(
        det.backbone, x, r0=cfg.model.r0, no_grad=True, sim_mode="per_patch"
    )
    assert s.shape == (4, 36)
    assert f_last.shape == (4, 192)

    means = s[:, 0::2]
    stds = s[:, 1::2]
    assert torch.all((means >= -1.0001) & (means <= 1.0001))
    assert torch.all(stds >= 0.0)
    assert det.head.mlp[0].in_features == 100

    # Context dropout=0.5 masks the whole context vector per sample with inverted scaling; gradients hit only head
    logits = det(x)
    assert logits.shape == (4,)
    logits.sum().backward()
    assert all(p.grad is None for p in det.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in det.head.parameters())
