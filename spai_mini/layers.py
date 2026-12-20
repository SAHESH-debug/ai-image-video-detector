"""Hand-written neural network building blocks with PyTorch-compatible parameter names.

Implemented without nn.Linear, nn.LayerNorm, nn.GELU, F.gelu, nn.Softmax,
F.softmax, nn.Dropout, or F.dropout while preserving exact `weight`/`bias`
parameter naming and shapes for strict=True checkpoint loading.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ManualLinear(nn.Module):
    """Affine linear transformation y = x @ W^T + b.

    Formula:
        y = x @ weight.T + bias   (weight: (out_features, in_features), bias: (out_features,))
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)
            if self.bias is not None:
                self.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(dtype=x.dtype) if self.weight.dtype != x.dtype else self.weight
        out = x @ w.t()
        if self.bias is not None:
            b = self.bias.to(dtype=out.dtype) if self.bias.dtype != out.dtype else self.bias
            out = out + b
        return out


class ManualLayerNorm(nn.Module):
    """Layer normalization using biased variance across the last normalized dimensions.

    Formula:
        mu  = mean(a, dim=-1, keepdim=True)
        var = mean((a - mu)^2, dim=-1, keepdim=True)     (biased variance)
        y   = weight * (a - mu) / sqrt(var + eps) + bias
    """

    def __init__(self, normalized_shape: int | tuple[int, ...], eps: float = 1e-5) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            shape = (int(normalized_shape),)
        else:
            shape = tuple(int(d) for d in normalized_shape)
        self.normalized_shape = shape
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(-len(self.normalized_shape), 0))
        a_f32 = a.float()
        mean = a_f32.mean(dim=dims, keepdim=True)
        diff = a_f32 - mean
        var = (diff * diff).mean(dim=dims, keepdim=True)
        normed = diff / torch.sqrt(var + self.eps)
        w = self.weight.float()
        b = self.bias.float()
        return (normed * w + b).to(dtype=a.dtype)


class ManualGELU(nn.Module):
    """Exact Gaussian Error Linear Unit (GELU) activation.

    Formula:
        GELU(a) = 0.5 * a * (1 + erf(a / sqrt(2)))
    """

    _INV_SQRT2 = 1.0 / math.sqrt(2.0)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        a_f32 = a.float()
        out = 0.5 * a_f32 * (1.0 + torch.erf(a_f32 * self._INV_SQRT2))
        return out.to(dtype=a.dtype)


def manual_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable softmax subtracting the maximum along `dim` before exp.

    Formula:
        m = max_{j} x_j
        softmax(x)_i = exp(x_i - m) / sum_j exp(x_j - m)
    """
    x_f32 = x.float()
    x_max = x_f32.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x_f32 - x_max)
    probs = exp_x / exp_x.sum(dim=dim, keepdim=True)
    return probs.to(dtype=x.dtype)


class ManualDropout(nn.Module):
    """Inverted dropout layer implemented with uniform random masking.

    Formula (training mode):
        mask = (rand > p) / (1 - p)
        y    = x * mask
    Identity during eval() or p == 0.
    """

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Dropout probability must be in [0, 1], got {p}")
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        if self.p == 1.0:
            return torch.zeros_like(x)
        keep_prob = 1.0 - self.p
        mask = (torch.rand(x.shape, device=x.device, dtype=torch.float32) > self.p).to(dtype=x.dtype)
        return (x * mask) / keep_prob
