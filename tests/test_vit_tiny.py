"""Stage 3 unit tests for TinyViT, baselines, and metrics/statistics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spai_mini.baselines import SimpleCNN, SupervisedTinyViT, build_baseline
from spai_mini.config import load_config
from spai_mini.layers import manual_softmax
from spai_mini.metrics import bootstrap_ci, compute_binary_metrics, mcnemar_test
from spai_mini.utils import load_checkpoint
from spai_mini.vit_tiny import MultiHeadSelfAttention, TinyViT, build_tiny_vit


@pytest.mark.parametrize("img_size", [32, 64])
def test_tiny_vit_shapes_and_param_count(img_size: int) -> None:
    """Verify TinyViT parameter count (~2.7M) and intermediate layer shapes at 32x32 and 64x64."""
    cfg_path = "configs/mfm_pretrain.yaml" if img_size == 32 else "configs/v2_mfm_pretrain.yaml"
    cfg = load_config(cfg_path)
    vit = build_tiny_vit(cfg)
    n_params = sum(p.numel() for p in vit.parameters())
    assert 2_500_000 <= n_params <= 2_900_000

    expected_tokens = (img_size // 4) ** 2 + 1
    x = torch.randn(4, 3, img_size, img_size)
    cls_out, layers = vit(x, return_layers=True)
    assert cls_out.shape == (4, 192)
    assert len(layers) == 6
    for h in layers:
        assert h.shape == (4, expected_tokens, 192)

    cls_only = vit(x, return_layers=False)
    assert isinstance(cls_only, torch.Tensor)
    assert cls_only.shape == (4, 192)


def test_vectorized_attention_matches_per_head_loop_and_loads_v1_ckpt() -> None:
    """Verify vectorized MultiHeadSelfAttention matches old per-head loop and preserves v1 ckpt loading."""
    torch.manual_seed(42)
    attn = MultiHeadSelfAttention(embed_dim=192, num_heads=3).eval()
    x = torch.randn(3, 257, 192)

    with torch.no_grad():
        vec_out = attn(x)

        b, n, c = x.shape
        qkv = attn.qkv(x).reshape(b, n, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        head_outs = []
        for h_idx in range(attn.num_heads):
            scores_h = (q[:, h_idx] @ k[:, h_idx].transpose(-2, -1)) * attn.scale
            weights_h = manual_softmax(scores_h, dim=-1)
            head_outs.append(weights_h.to(dtype=v.dtype) @ v[:, h_idx])
        loop_out = attn.proj(torch.cat(head_outs, dim=-1))

    max_diff = float((vec_out - loop_out).abs().max().item())
    assert max_diff < 1e-5

    v1_ckpt = Path("weights/mfm_tinyvit.pt")
    if v1_ckpt.exists():
        vit_32 = build_tiny_vit(load_config("configs/mfm_pretrain.yaml"))
        load_checkpoint(v1_ckpt, vit_32, map_location="cpu", strict=True)


def test_baselines_forward_and_gradients() -> None:
    """Verify SimpleCNN and SupervisedTinyViT output (B,) logits and backpropagate."""
    x = torch.randn(4, 3, 32, 32)

    cnn = build_baseline(load_config("configs/baselines/cnn.yaml"))
    assert isinstance(cnn, SimpleCNN)
    out_cnn = cnn(x)
    assert out_cnn.shape == (4,)
    out_cnn.sum().backward()

    vit_sup = build_baseline(load_config("configs/baselines/vit_sup.yaml"))
    assert isinstance(vit_sup, SupervisedTinyViT)
    out_vit = vit_sup(x)
    assert out_vit.shape == (4,)
    out_vit.sum().backward()


def test_metrics_bootstrap_and_mcnemar() -> None:
    """Verify ROC-AUC, TPR@FPR<=5%, bootstrap CIs, and McNemar's test."""
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 100 + [1] * 100)
    probs_good = np.concatenate([rng.uniform(0.0, 0.35, 100), rng.uniform(0.65, 1.0, 100)])
    probs_weak = np.concatenate([rng.uniform(0.2, 0.6, 100), rng.uniform(0.4, 0.8, 100)])

    m = compute_binary_metrics(y_true, probs_good)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["acc_05"] == pytest.approx(1.0)
    assert m["tpr_at_fpr5"] == pytest.approx(1.0)

    mean_auc, lo, hi = bootstrap_ci(y_true, probs_weak, lambda yt, yp: float(compute_binary_metrics(yt, yp)["roc_auc"]), n_boot=200)
    assert 0.5 <= lo <= mean_auc <= hi <= 1.0

    pred_a = (probs_good >= 0.5).astype(np.int64)
    pred_b = (probs_weak >= 0.5).astype(np.int64)
    mc = mcnemar_test(y_true, pred_a, pred_b)
    assert mc["p_value"] < 1e-4
