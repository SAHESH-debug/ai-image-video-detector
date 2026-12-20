"""Supervised baseline models: SimpleCNN and end-to-end SupervisedTinyViT."""

from __future__ import annotations

import torch
import torch.nn as nn

from spai_mini.config import Config
from spai_mini.vit_tiny import TinyViT, build_tiny_vit


class SimpleCNN(nn.Module):
    """3-block CNN (32-64-128 channels, BN, ReLU, MaxPool) + GAP + Linear head."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return fake-class logits of shape (B,)."""
        h = self.pool(self.features(x)).flatten(1)
        return self.classifier(h).squeeze(-1)


class SupervisedTinyViT(nn.Module):
    """End-to-end randomly initialized TinyViT + linear binary classification head."""

    def __init__(self, backbone: TinyViT) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return fake-class logits of shape (B,)."""
        cls_out = self.backbone(x, return_layers=False)
        assert isinstance(cls_out, torch.Tensor)
        return self.head(cls_out).squeeze(-1)


def build_baseline(cfg: Config) -> nn.Module:
    """Build baseline classifier specified by cfg.train.baseline_arch."""
    arch = cfg.train.baseline_arch.lower()
    if arch == "cnn":
        return SimpleCNN(in_channels=cfg.model.in_channels)
    if arch == "vit_sup":
        return SupervisedTinyViT(build_tiny_vit(cfg))
    raise ValueError(f"Unknown baseline architecture: {cfg.train.baseline_arch}")
