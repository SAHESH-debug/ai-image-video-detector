"""Step 4 parity tests: hand-written NN layers, strict=True checkpoint order, and 256-image parity."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from spai_mini.baselines import build_baseline
from spai_mini.config import load_config
from spai_mini.heads import build_spai_detector, extract_spectral_features
from spai_mini.layers import (
    ManualDropout,
    ManualGELU,
    ManualLayerNorm,
    ManualLinear,
    manual_softmax,
)
from spai_mini.mfm import build_mfm_model
from spai_mini.utils import load_checkpoint, setup_amp
from spai_mini.vit_tiny import MultiHeadSelfAttention, PatchEmbed, build_tiny_vit


class _BuiltinPatchEmbed(nn.Module):
    def __init__(self, img_size: int = 32, patch_size: int = 4, in_channels: int = 3, embed_dim: int = 192) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _BuiltinMHSA(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class _BuiltinMLP(nn.Module):
    def __init__(self, embed_dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _BuiltinBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = _BuiltinMHSA(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = _BuiltinMLP(embed_dim, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class _BuiltinTinyViT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = _BuiltinPatchEmbed(32, 4, 3, 192)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 192))
        self.pos_embed = nn.Parameter(torch.zeros(1, 65, 192))
        self.blocks = nn.ModuleList([_BuiltinBlock(192, 3, 4.0) for _ in range(6)])
        self.norm = nn.LayerNorm(192)

    def forward(self, x: torch.Tensor, return_layers: bool = True):
        b = x.shape[0]
        patches = self.patch_embed(x)
        hidden = torch.cat([self.cls_token.expand(b, -1, -1), patches], dim=1) + self.pos_embed
        layers = []
        for blk in self.blocks:
            hidden = blk(hidden)
            if return_layers:
                layers.append(hidden)
        cls_out = self.norm(hidden)[:, 0]
        return (cls_out, layers) if return_layers else cls_out


class _BuiltinHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.sim_norm = nn.LayerNorm(18)
        self.context_proj = nn.Linear(192, 64)
        self.mlp = nn.Sequential(nn.Linear(82, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, s: torch.Tensor, f_last: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([self.sim_norm(s.float()), self.context_proj(f_last.float())], dim=-1)
        return self.mlp(feat).squeeze(-1)


class _BuiltinSPAIDetector(nn.Module):
    def __init__(self, r0: float = 8.0) -> None:
        super().__init__()
        self.backbone = _BuiltinTinyViT()
        self.head = _BuiltinHead()
        self.r0 = r0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s, f_last = extract_spectral_features(self.backbone, x, r0=self.r0, no_grad=True)  # type: ignore[arg-type]
        return self.head(s, f_last)


class _BuiltinSupViT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _BuiltinTinyViT()
        self.head = nn.Linear(192, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x, return_layers=False)).squeeze(-1)


def test_layer_primitives_parity_and_gradients() -> None:
    """Compare ManualLinear, ManualLayerNorm, ManualGELU, manual_softmax, PatchEmbed, MHSA, Dropout vs PyTorch."""
    torch.manual_seed(42)

    # 1. ManualLinear vs nn.Linear
    x_in = torch.randn(4, 16, 64, requires_grad=True)
    lin_m = ManualLinear(64, 32)
    lin_r = nn.Linear(64, 32)
    lin_r.load_state_dict(lin_m.state_dict(), strict=True)
    y_m, y_r = lin_m(x_in), lin_r(x_in)
    assert float((y_m - y_r).abs().max()) <= 1e-6
    g_m = torch.autograd.grad(y_m.sum(), (x_in, lin_m.weight, lin_m.bias), retain_graph=True)
    g_r = torch.autograd.grad(y_r.sum(), (x_in, lin_r.weight, lin_r.bias))
    assert max(float((a - b).abs().max()) for a, b in zip(g_m, g_r)) <= 1e-5

    # 2. ManualLayerNorm vs nn.LayerNorm (float32 & bfloat16)
    ln_m = ManualLayerNorm(64)
    ln_r = nn.LayerNorm(64)
    with torch.no_grad():
        ln_m.weight.copy_(torch.randn(64))
        ln_m.bias.copy_(torch.randn(64))
    ln_r.load_state_dict(ln_m.state_dict(), strict=True)
    y_lm, y_lr = ln_m(x_in), ln_r(x_in)
    assert float((y_lm - y_lr).abs().max()) <= 1e-5
    x_bf = x_in.detach().to(torch.bfloat16)
    assert float((ln_m(x_bf).float() - ln_r(x_bf).float()).abs().max()) <= 1e-3

    # 3. ManualGELU vs nn.GELU
    gelu_m, gelu_r = ManualGELU(), nn.GELU()
    assert float((gelu_m(x_in) - gelu_r(x_in)).abs().max()) <= 1e-6

    # 4. manual_softmax vs torch.softmax (including extreme logits)
    x_ext = torch.cat([torch.randn(4, 32) * 10.0, torch.tensor([[100.0, -100.0] * 16] * 4)], dim=-1)
    assert float((manual_softmax(x_ext, dim=-1) - torch.softmax(x_ext, dim=-1)).abs().max()) <= 1e-6

    # 5. PatchEmbed vs nn.Conv2d(stride=4)
    img = torch.randn(3, 3, 32, 32)
    pe_m = PatchEmbed(32, 4, 3, 192)
    pe_r = _BuiltinPatchEmbed(32, 4, 3, 192)
    pe_r.load_state_dict(pe_m.state_dict(), strict=True)
    assert float((pe_m(img) - pe_r(img)).abs().max()) <= 1e-5

    # 6. MultiHeadSelfAttention vs F.scaled_dot_product_attention
    tok = torch.randn(2, 65, 192)
    attn_m = MultiHeadSelfAttention(192, 3)
    attn_r = _BuiltinMHSA(192, 3)
    attn_r.load_state_dict(attn_m.state_dict(), strict=True)
    assert float((attn_m(tok) - attn_r(tok)).abs().max()) <= 1e-5

    # 7. ManualDropout (eval identity + train scaling)
    drop = ManualDropout(p=0.3)
    drop.eval()
    assert torch.equal(drop(tok), tok)
    drop.train()
    torch.manual_seed(0)
    ones = torch.ones(2000, 100)
    out_d = drop(ones)
    zero_frac = float((out_d == 0).float().mean())
    assert abs(zero_frac - 0.3) < 0.02
    assert abs(float(out_d.mean()) - 1.0) < 0.03


def test_all_saved_checkpoints_strict_load_and_order() -> None:
    """Rule 1 check: verify existing checkpoints load with strict=True and identical state_dict key order."""
    cfg_clean = load_config("configs/detector_clean.yaml")

    for ckpt in ("weights/mfm_tinyvit.pt", "weights/mfm_tinyvit_best.pt"):
        if Path(ckpt).exists():
            vit = build_tiny_vit(cfg_clean, drop_path=0.0)
            payload = load_checkpoint(ckpt, vit, strict=True)
            assert list(vit.state_dict().keys()) == list(payload["model_state"].keys())

    if Path("weights/mfm_full_last.pt").exists():
        mfm = build_mfm_model(load_config("configs/mfm_pretrain.yaml"))
        payload = load_checkpoint("weights/mfm_full_last.pt", mfm, strict=True)
        assert list(mfm.state_dict().keys()) == list(payload["model_state"].keys())

    if Path("weights/baseline_vit_sup_best.pt").exists():
        vit_sup = build_baseline(load_config("configs/baselines/vit_sup.yaml"))
        payload = load_checkpoint("weights/baseline_vit_sup_best.pt", vit_sup, strict=True)
        assert list(vit_sup.state_dict().keys()) == list(payload["model_state"].keys())

    for cfg_p, ckpt_p in [
        ("configs/detector_clean.yaml", "weights/detector_clean_best.pt"),
        ("configs/detector_robust.yaml", "weights/detector_robust_best.pt"),
    ]:
        if Path(ckpt_p).exists():
            det = build_spai_detector(load_config(cfg_p), load_backbone_weights=False)
            payload = load_checkpoint(ckpt_p, det, strict=True)
            assert list(det.state_dict().keys()) == list(payload["model_state"].keys())


def test_checkpoint_256_real_images_layers_parity() -> None:
    """Rule 2 check: loaded checkpoints vs built-in PyTorch mirror on 256 real CIFAKE test images."""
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

    x_cpu = torch.stack([TF.to_tensor(Image.open(Path(".") / r["path"]).convert("RGB")) for r in rows], dim=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = x_cpu.to(device)
    amp_ctx, _ = setup_amp(device, "bfloat16")

    for name, cfg_p, ckpt_p, kind in [
        ("detector_clean", "configs/detector_clean.yaml", "weights/detector_clean_best.pt", "detector"),
        ("detector_robust", "configs/detector_robust.yaml", "weights/detector_robust_best.pt", "detector"),
        ("baseline_vit_sup", "configs/baselines/vit_sup.yaml", "weights/baseline_vit_sup_best.pt", "vit_sup"),
    ]:
        if not Path(ckpt_p).exists():
            pytest.skip(f"Checkpoint {ckpt_p} not present")
        cfg = load_config(cfg_p)
        if kind == "detector":
            mod_man = build_spai_detector(cfg, load_backbone_weights=False).to(device)
            mod_ref = _BuiltinSPAIDetector(r0=cfg.model.r0).to(device)
        else:
            mod_man = build_baseline(cfg).to(device)
            mod_ref = _BuiltinSupViT().to(device)

        load_checkpoint(ckpt_p, mod_man, map_location=device, strict=True)
        load_checkpoint(ckpt_p, mod_ref, map_location=device, strict=True)
        mod_man.eval()
        mod_ref.eval()

        with torch.no_grad():
            l_man = mod_man(x).float()
            l_ref = mod_ref(x).float()
            p_man, p_ref = torch.sigmoid(l_man), torch.sigmoid(l_ref)

            with amp_ctx():
                l_man_bf = mod_man(x).float()
                l_ref_bf = mod_ref(x).float()
            p_man_bf, p_ref_bf = torch.sigmoid(l_man_bf), torch.sigmoid(l_ref_bf)

        f32_logit_diff = float((l_man - l_ref).abs().max())
        f32_prob_diff = float((p_man - p_ref).abs().max())
        bf16_prob_diff = float((p_man_bf - p_ref_bf).abs().max())
        print(
            f"\n[{name} 256-real Step 4 parity] "
            f"fp32 logit_diff={f32_logit_diff:.3e}, prob_diff={f32_prob_diff:.3e} | "
            f"bf16 prob_diff={bf16_prob_diff:.3e}"
        )
        assert f32_logit_diff <= 1e-4
        assert f32_prob_diff <= 1e-4
