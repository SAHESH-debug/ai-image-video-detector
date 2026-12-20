"""SPAI-style spectral reconstruction similarity, context vector, and detector head (Stage B2).

Comparison with official SPAI (mever-team/spai, spai/models/sid.py FrequencyRestorationEstimator):
- Matches SPAI's core 3-branch design (x, low-pass x_low, high-pass x_high at radius r0) and the
  3 pairwise cosine similarities per Transformer block:
      cos(h_l(x), h_l(x_low)), cos(h_l(x), h_l(x_high)), cos(h_l(x_low), h_l(x_high))
- Differences from official SPAI:
  1. Fixed native patch inputs (64x64 in v2 with N=256 patches, or 32x32 in v1 legacy with N=64)
     plus test-time multi-crop logit aggregation (16 texture crops) replace official SPAI's
     arbitrary-resolution Spectral Context Attention (SCA) over variable token grids.
  2. v2 (`sim_mode="per_patch"`) computes cosine similarity *per spatial patch* (shape B x N) and
     aggregates hand-coded mean and population std across patches per block/pair -> 6 * 3 * 2 = 36
     features (matching official SPAI's spatial summary while retaining v1 `pooled` 18-dim path).
  3. Uses Linear(192 -> 64) on final-layer pooled features f_L(x) as context vector c, with whole-vector
     structured `context_dropout` (default 0.5) so the head must preserve sensitivity to s rather
     than degenerating into a pure context probe. No band-energy features are added.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from spai_mini.config import Config
from spai_mini.fft_utils import filter_image, high_pass_mask, low_pass_mask
from spai_mini.layers import ManualDropout, ManualGELU, ManualLayerNorm, ManualLinear
from spai_mini.utils import load_checkpoint
from spai_mini.vit_tiny import TinyViT, build_tiny_vit


def manual_cosine_similarity(
    a: torch.Tensor,
    b: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute elementwise cosine similarity between `a` and `b` along `dim`.

    Formula:
        cos(a, b) = sum(a * b) / (norm(a) * norm(b) + eps)
    where norm(x) = sqrt(sum(x * x)). Computed in float32 for numerical stability.
    """
    a_f = a.float()
    b_f = b.float()
    dot = (a_f * b_f).sum(dim=dim)
    norm_a = torch.sqrt((a_f * a_f).sum(dim=dim))
    norm_b = torch.sqrt((b_f * b_f).sum(dim=dim))
    return dot / (norm_a * norm_b + eps)


def extract_spectral_features(
    backbone: TinyViT,
    x: torch.Tensor,
    r0: float = 8.0,
    no_grad: bool = True,
    sim_mode: str = "pooled",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract spectral similarity vector `s` and 192-dim final pooled features `f_L(x)`.

    Modes:
        - "pooled" (v1 legacy, 18 dims): mean-pools patch tokens first -> 3 cosines per block.
        - "per_patch" (v2 default, 36 dims): computes cosine similarity per spatial patch (B, N),
          then aggregates hand-coded mean and biased std across N patches -> 6 stats per block.
    """
    if sim_mode not in ("pooled", "per_patch"):
        raise ValueError(f"Unsupported sim_mode '{sim_mode}'; choose 'pooled' or 'per_patch'.")

    b, _, h, w = x.shape
    m_low = low_pass_mask(h, w, r=r0, device=x.device, dtype=torch.float32)
    m_high = high_pass_mask(h, w, r=r0, device=x.device, dtype=torch.float32)

    x_low = filter_image(x, m_low).to(dtype=x.dtype)
    x_high = filter_image(x, m_high).to(dtype=x.dtype)
    stacked = torch.cat([x, x_low, x_high], dim=0)

    if no_grad:
        with torch.no_grad():
            _, layers = backbone(stacked, return_layers=True)
    else:
        _, layers = backbone(stacked, return_layers=True)

    sims: list[torch.Tensor] = []
    f_last_orig: torch.Tensor | None = None

    for layer_hidden in layers:
        patches = layer_hidden[:, 1:, :].float()  # (3B, N, D)
        if sim_mode == "pooled":
            pooled = patches.mean(dim=1)
            f_orig, f_low, f_high = pooled[:b], pooled[b : 2 * b], pooled[2 * b :]
            sim_ol = manual_cosine_similarity(f_orig, f_low, dim=-1, eps=1e-8)
            sim_oh = manual_cosine_similarity(f_orig, f_high, dim=-1, eps=1e-8)
            sim_lh = manual_cosine_similarity(f_low, f_high, dim=-1, eps=1e-8)
            sims.extend([sim_ol, sim_oh, sim_lh])
            f_last_orig = f_orig
        else:
            p_orig, p_low, p_high = patches[:b], patches[b : 2 * b], patches[2 * b :]
            for p_a, p_b in ((p_orig, p_low), (p_orig, p_high), (p_low, p_high)):
                cos_patch = manual_cosine_similarity(p_a, p_b, dim=-1, eps=1e-8)  # (B, N)
                mu_p = cos_patch.mean(dim=1)
                std_p = torch.sqrt(((cos_patch - mu_p.unsqueeze(1)).pow(2)).mean(dim=1) + 1e-8)
                sims.extend([mu_p, std_p])
            f_last_orig = p_orig.mean(dim=1)

    assert f_last_orig is not None
    s = torch.stack(sims, dim=-1)  # (B, 18) or (B, 36)
    return s, f_last_orig


class SpectralClassifierHead(nn.Module):
    """SPAI-style MLP head combining LayerNorm'd spectral similarities `s` and context `c`."""

    def __init__(
        self,
        num_layers: int = 6,
        embed_dim: int = 192,
        context_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        use_similarity: bool = True,
        use_context: bool = True,
        sim_mode: str = "pooled",
        context_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if not use_similarity and not use_context:
            raise ValueError("At least one of `use_similarity` or `use_context` must be True.")
        if not (0.0 <= context_dropout < 1.0):
            raise ValueError(f"context_dropout must be in [0, 1), got {context_dropout}")
        self.use_similarity = use_similarity
        self.use_context = use_context
        self.sim_mode = sim_mode
        self.context_dropout = float(context_dropout)
        per_layer = 6 if sim_mode == "per_patch" else 3
        self.sim_dim = per_layer * num_layers

        self.sim_norm = ManualLayerNorm(self.sim_dim) if use_similarity else None
        self.context_proj = ManualLinear(embed_dim, context_dim) if use_context else None

        in_dim = (self.sim_dim if use_similarity else 0) + (context_dim if use_context else 0)
        self.mlp = nn.Sequential(
            ManualLinear(in_dim, hidden_dim),
            ManualGELU(),
            ManualDropout(dropout),
            ManualLinear(hidden_dim, 1),
        )

    def forward(self, s: torch.Tensor, f_last: torch.Tensor) -> torch.Tensor:
        """Classify from pre-extracted (s, f_last) features and return (B,) fake logits."""
        parts: list[torch.Tensor] = []
        if self.sim_norm is not None:
            parts.append(self.sim_norm(s.float()))
        if self.context_proj is not None:
            c = self.context_proj(f_last.float())
            # Whole-vector context dropout (inverted scaling) when s is also present
            if self.training and self.use_similarity and self.context_dropout > 0.0:
                keep_prob = 1.0 - self.context_dropout
                mask = (
                    torch.rand((c.shape[0], 1), device=c.device, dtype=torch.float32)
                    > self.context_dropout
                ).to(dtype=c.dtype) / keep_prob
                c = c * mask
            parts.append(c)
        feat = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        return self.mlp(feat).squeeze(-1)


class SPAIDetector(nn.Module):
    """Full Track B SPAI detector: TinyViT backbone + spectral feature extraction + head."""

    def __init__(
        self,
        backbone: TinyViT,
        head: SpectralClassifierHead,
        r0: float = 8.0,
        freeze_backbone: bool = True,
        finetune_blocks: int = 0,
        sim_mode: str = "pooled",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.r0 = float(r0)
        self.freeze_backbone = freeze_backbone
        self.finetune_blocks = int(finetune_blocks)
        self.sim_mode = sim_mode
        self._apply_freeze_policy()

    def _apply_freeze_policy(self) -> None:
        if not self.freeze_backbone:
            self.backbone.requires_grad_(True)
            return

        self.backbone.requires_grad_(False)
        if self.finetune_blocks > 0:
            for blk in self.backbone.blocks[-self.finetune_blocks :]:
                blk.requires_grad_(True)
            # The detector reads pre-norm patch states, not the final CLS token.

    def train(self, mode: bool = True) -> "SPAIDetector":
        """Keep frozen backbone layers in eval mode even when training the detector head."""
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
            if mode and self.finetune_blocks > 0:
                for blk in self.backbone.blocks[-self.finetune_blocks :]:
                    blk.train()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run full 3-view spectral extraction + head and return (B,) fake logits."""
        no_grad = self.freeze_backbone and self.finetune_blocks == 0
        s, f_last = extract_spectral_features(
            self.backbone,
            x,
            r0=self.r0,
            no_grad=no_grad,
            sim_mode=self.sim_mode,
        )
        return self.head(s, f_last)


def build_spai_detector(cfg: Config, load_backbone_weights: bool = True) -> SPAIDetector:
    """Construct SPAIDetector from Config, optionally loading MFM pretrained backbone weights."""
    backbone = build_tiny_vit(cfg, drop_path=0.0)
    if load_backbone_weights and not cfg.train.random_backbone:
        load_checkpoint(cfg.train.backbone_checkpoint, backbone, map_location="cpu", strict=True)

    sim_mode = getattr(cfg.model, "sim_mode", "pooled")
    ctx_dropout = float(getattr(cfg.model, "context_dropout", 0.0))
    head = SpectralClassifierHead(
        num_layers=cfg.model.depth,
        embed_dim=cfg.model.embed_dim,
        context_dim=cfg.model.context_dim,
        hidden_dim=cfg.model.head_hidden_dim,
        dropout=cfg.model.head_dropout,
        use_similarity=cfg.model.use_similarity,
        use_context=cfg.model.use_context,
        sim_mode=sim_mode,
        context_dropout=ctx_dropout,
    )
    ft_blocks = cfg.train.finetune_blocks if cfg.train.partial_finetune else 0
    return SPAIDetector(
        backbone=backbone,
        head=head,
        r0=cfg.model.r0,
        freeze_backbone=True,
        finetune_blocks=ft_blocks,
        sim_mode=sim_mode,
    )
