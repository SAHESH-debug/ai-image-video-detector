"""TinyViT backbone for 32x32 / 64x64 images (patch size 4, embed dim 192, depth 6, ~2.7M params)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from spai_mini.config import Config
from spai_mini.layers import (
    ManualGELU,
    ManualLayerNorm,
    ManualLinear,
    manual_softmax,
)


class DropPath(nn.Module):
    """Stochastic depth per sample (residual branch drop during training)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        if not 0 <= drop_prob < 1:
            raise ValueError("drop_prob must be less than one")
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_mask = (torch.rand(shape, device=x.device, dtype=torch.float32) < keep_prob).to(dtype=x.dtype)
        return (x / keep_prob) * random_mask


class _PatchLinearProj(nn.Module):
    """Linear projection storing weights in (embed_dim, C, P, P) shape for strict checkpoint parity."""

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.weight = nn.Parameter(
            torch.empty(self.embed_dim, self.in_channels, self.patch_size, self.patch_size)
        )
        self.bias = nn.Parameter(torch.zeros(self.embed_dim))
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        # Formula: y = patches @ reshape(weight, (embed_dim, C*P*P))^T + bias
        w_flat = self.weight.reshape(self.embed_dim, -1)
        w = w_flat.to(dtype=patches.dtype) if w_flat.dtype != patches.dtype else w_flat
        out = patches @ w.t()
        b = self.bias.to(dtype=out.dtype) if self.bias.dtype != out.dtype else self.bias
        return out + b


class PatchEmbed(nn.Module):
    """Split (B, C, H, W) image into non-overlapping P x P patch embeddings (no Conv2d).

    Formula:
        Reshape (B, C, H/P, P, W/P, P) -> permute -> (B, N, C*P*P), then project
        y = patches @ W_flat^T + bias.
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = _PatchLinearProj(in_channels=in_channels, embed_dim=embed_dim, patch_size=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch_size
        gh, gw = h // p, w // p
        patches = x.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c * p * p)
        return self.proj(patches)


class MultiHeadSelfAttention(nn.Module):
    """Hand-written multi-head self-attention without F.scaled_dot_product_attention.

    Formula:
        Attn_h(Q_h, K_h, V_h) = manual_softmax(Q_h K_h^T / sqrt(d_k), dim=-1) @ V_h
        out = concat_{h=1..H}(Attn_h) @ W_proj^T + b_proj
    """

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = ManualLinear(embed_dim, embed_dim * 3, bias=True)
        self.proj = ManualLinear(embed_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each: (B, H, N, head_dim)

        # Vectorized scaled dot-product attention across all heads with hand-written softmax.
        scores = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        weights = manual_softmax(scores, dim=-1)
        attn_out = weights.to(dtype=v.dtype) @ v  # (B, H, N, head_dim)
        out = attn_out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class MLP(nn.Module):
    """Feed-forward network with ManualLinear and ManualGELU activation."""

    def __init__(self, embed_dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = ManualLinear(embed_dim, hidden_dim)
        self.act = ManualGELU()
        self.fc2 = ManualLinear(hidden_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-norm ViT transformer block using ManualLayerNorm."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = ManualLayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads)
        self.drop_path1 = DropPath(drop_path)
        self.norm2 = ManualLayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class TinyViT(nn.Module):
    """Compact Vision Transformer for 32x32 or 64x64 inputs (~2.7M parameters).

    Architecture:
        - PatchEmbed(img_size, patch=4) -> 64 (at 32x32) or 256 (at 64x64) patch tokens + 1 CLS token
        - Learnable positional embeddings (1 x (N + 1) x 192)
        - 6 pre-norm Transformer blocks (embed_dim=192, heads=3, mlp_ratio=4)
        - Final ManualLayerNorm
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth

        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        dpr = torch.linspace(0.0, float(drop_path), steps=depth).tolist()
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio, drop_path=dpr[i])
                for i in range(depth)
            ]
        )
        self.norm = ManualLayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, (ManualLinear, _PatchLinearProj)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, ManualLayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_layers: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode (B, 3, 32, 32) images.

        Returns:
            If return_layers=True: (cls_out, layers) where cls_out is (B, 192) after final
            LayerNorm and layers is a list of length `depth` with (B, 65, 192) hidden states.
            If return_layers=False: cls_out of shape (B, 192).
        """
        b = x.shape[0]
        patches = self.patch_embed(x)  # (B, 64, 192)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        hidden = torch.cat([cls_tokens, patches], dim=1) + self.pos_embed

        layers: list[torch.Tensor] = []
        for blk in self.blocks:
            hidden = blk(hidden)
            if return_layers:
                layers.append(hidden)

        cls_out = self.norm(hidden)[:, 0]
        if return_layers:
            return cls_out, layers
        return cls_out

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Encode (B, C, H, W) and return normalized final patch tokens (B, num_patches, embed_dim)."""
        b = x.shape[0]
        patches = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        hidden = torch.cat([cls_tokens, patches], dim=1) + self.pos_embed
        for blk in self.blocks:
            hidden = blk(hidden)
        return self.norm(hidden)[:, 1:, :]


def build_tiny_vit(cfg: Config, drop_path: float | None = None) -> TinyViT:
    """Construct TinyViT from Config."""
    dp = cfg.model.drop_path if drop_path is None else float(drop_path)
    return TinyViT(
        img_size=cfg.data.image_size,
        patch_size=cfg.model.patch_size,
        in_channels=cfg.model.in_channels,
        embed_dim=cfg.model.embed_dim,
        depth=cfg.model.depth,
        num_heads=cfg.model.num_heads,
        mlp_ratio=cfg.model.mlp_ratio,
        drop_path=dp,
    )
