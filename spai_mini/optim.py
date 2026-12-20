"""Hand-written optimization primitives: stable BCE-with-logits, AdamW, SGD+momentum, and LR schedulers."""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch


def bce_with_logits_manual(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Numerically stable binary cross-entropy from raw logits (mean over batch).

    Formula:
        L(z, y) = max(z, 0) - z * y + log(1 + exp(-|z|))
        loss    = mean(L(z, y))
    Computed in float32 for AMP numerical stability without calling torch.nn.BCEWithLogitsLoss
    or F.binary_cross_entropy*.
    """
    z = logits.float()
    y = targets.float()
    if z.shape != y.shape:
        raise ValueError(f"Shape mismatch in bce_with_logits_manual: logits={z.shape}, targets={y.shape}")
    is_nonneg = z >= 0.0
    max_z = torch.where(is_nonneg, z, torch.zeros_like(z))
    abs_z = torch.where(is_nonneg, z, -z)
    per_sample = max_z - z * y + torch.log1p(torch.exp(-abs_z))
    return per_sample.mean()


def _normalize_param_groups(
    params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
    defaults: dict[str, Any],
) -> list[dict[str, Any]]:
    raw = list(params)
    if not raw:
        raise ValueError("Optimizer received an empty parameter list.")
    if isinstance(raw[0], torch.Tensor):
        groups: list[dict[str, Any]] = [{"params": raw}]
    else:
        groups = [dict(g) for g in raw]  # type: ignore[arg-type]

    normalized: list[dict[str, Any]] = []
    for g in groups:
        entry = dict(defaults)
        entry.update(g)
        entry["params"] = list(entry["params"])
        normalized.append(entry)
    return normalized


class _ManualOptimizerBase:
    """Minimal Optimizer interface supporting param_groups, zero_grad, and checkpoint state_dict."""

    def __init__(self, param_groups: list[dict[str, Any]], defaults: dict[str, Any]) -> None:
        self.defaults = dict(defaults)
        self.param_groups = param_groups
        self.state: dict[torch.Tensor, dict[str, Any]] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear parameter gradients before backward."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.detach_()
                        p.grad.zero_()

    def state_dict(self) -> dict[str, Any]:
        """Serialize optimizer states and hyperparameters (compatible with save_checkpoint)."""
        param_to_idx: dict[int, int] = {}
        idx = 0
        packed_groups: list[dict[str, Any]] = []
        for group in self.param_groups:
            param_indices: list[int] = []
            for p in group["params"]:
                pid = id(p)
                if pid not in param_to_idx:
                    param_to_idx[pid] = idx
                    idx += 1
                param_indices.append(param_to_idx[pid])
            packed = {k: v for k, v in group.items() if k != "params"}
            packed["params"] = param_indices
            packed_groups.append(packed)

        packed_state: dict[int, dict[str, Any]] = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p in self.state:
                    pid_idx = param_to_idx[id(p)]
                    packed_state[pid_idx] = {
                        k: (v.clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in self.state[p].items()
                    }
        return {"state": packed_state, "param_groups": packed_groups}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer states and group hyperparameters."""
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError("Loaded state_dict has a different number of parameter groups.")

        idx_to_param: dict[int, torch.Tensor] = {}
        for cur_g, saved_g in zip(self.param_groups, saved_groups):
            if len(cur_g["params"]) != len(saved_g["params"]):
                raise ValueError("Loaded parameter group size mismatch.")
            for p, p_idx in zip(cur_g["params"], saved_g["params"]):
                idx_to_param[int(p_idx)] = p
            for k, v in saved_g.items():
                if k != "params":
                    cur_g[k] = v

        self.state = {}
        for p_idx, st in state_dict["state"].items():
            p = idx_to_param[int(p_idx)]
            self.state[p] = {
                k: (v.to(device=p.device, dtype=p.dtype) if isinstance(v, torch.Tensor) else v)
                for k, v in st.items()
            }


class ManualAdamW(_ManualOptimizerBase):
    """Decoupled Weight Decay Adam (AdamW) implemented directly on tensors.

    Formula (per parameter theta at step t = 1, 2, ...):
        m_t   = beta_1 * m_{t-1} + (1 - beta_1) * g_t
        v_t   = beta_2 * v_{t-1} + (1 - beta_2) * g_t^2
        m_hat = m_t / (1 - beta_1^t)
        v_hat = v_t / (1 - beta_2^t)
        theta = theta - lr * (m_hat / (sqrt(v_hat) + eps) + wd * theta)
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        groups = _normalize_param_groups(params, defaults)
        for g in groups:
            g.setdefault("initial_lr", float(g["lr"]))
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self) -> None:
        """Perform one AdamW parameter update across all parameter groups."""
        for group in self.param_groups:
            lr = float(group["lr"])
            b1, b2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("ManualAdamW does not support sparse gradients.")

                st = self.state.setdefault(p, {})
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)

                st["step"] += 1
                t = int(st["step"])
                m = st["exp_avg"]
                v = st["exp_avg_sq"]

                if g.dtype != p.dtype:
                    g = g.to(dtype=p.dtype)
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).add_(g * g, alpha=1.0 - b2)

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                step_size = lr / (1.0 - (b1 ** t))
                denom = (torch.sqrt(v) / math.sqrt(1.0 - (b2 ** t))) + eps
                p.add_(step_size * (m / denom), alpha=-1.0)


class ManualSGD(_ManualOptimizerBase):
    """SGD with heavy-ball momentum implemented directly on tensors.

    Formula:
        g_reg = g + wd * theta          (if weight_decay != 0)
        v     = mu * v + g_reg
        theta = theta - lr * v
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
        }
        groups = _normalize_param_groups(params, defaults)
        for g in groups:
            g.setdefault("initial_lr", float(g["lr"]))
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self) -> None:
        """Perform one SGD(+momentum) parameter update across all parameter groups."""
        for group in self.param_groups:
            lr = float(group["lr"])
            mu = float(group["momentum"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0.0:
                    g = g + wd * p

                if mu != 0.0:
                    st = self.state.setdefault(p, {})
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = g.clone()
                        v = st["momentum_buffer"]
                    else:
                        v = st["momentum_buffer"]
                        v.mul_(mu).add_(g)
                else:
                    v = g
                p.sub_(lr * v)


class WarmupCosineScheduler:
    """Linear warmup followed by cosine decay LR schedule updating optimizer.param_groups directly.

    Formula (at 0-based epoch index t):
        If warmup_epochs > 0 and t < warmup_epochs:
            lr_t = base_lr * (t + 1) / warmup_epochs
        Else:
            progress = min(1.0, (t - warmup_epochs) / max(1, total_epochs - warmup_epochs))
            lr_t     = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * progress))
    Calls step(0) on initialization so epoch 1 starts at the warmed-up LR (matching LambdaLR).
    """

    def __init__(
        self,
        optimizer: _ManualOptimizerBase | Any,
        total_epochs: int,
        warmup_epochs: int,
        min_lr: float = 1e-6,
    ) -> None:
        self.optimizer = optimizer
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.min_lr = float(min_lr)
        self.base_lrs = [float(g.get("initial_lr", g["lr"])) for g in optimizer.param_groups]
        self.last_epoch = 0
        self._apply_lr(0)

    def _compute_lr(self, base_lr: float, epoch_idx: int) -> float:
        if self.warmup_epochs > 0 and epoch_idx < self.warmup_epochs:
            return base_lr * float(epoch_idx + 1) / float(self.warmup_epochs)
        span = max(1, self.total_epochs - self.warmup_epochs)
        progress = min(1.0, float(epoch_idx - self.warmup_epochs) / float(span))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = self.min_lr / max(base_lr, 1e-12)
        factor = min_ratio + (1.0 - min_ratio) * cosine
        return base_lr * factor

    def _apply_lr(self, epoch_idx: int) -> None:
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = self._compute_lr(base_lr, epoch_idx)

    def step(self) -> None:
        """Advance one epoch and update learning rates in optimizer.param_groups."""
        self.last_epoch += 1
        self._apply_lr(self.last_epoch)


class CosineScheduler:
    """Cosine annealing LR schedule matching CosineAnnealingLR(T_max, eta_min) without torch.optim.

    Formula (after t calls to step(), t = 0..T_max):
        lr_t = eta_min + 0.5 * (base_lr - eta_min) * (1 + cos(pi * t / T_max))
    Epoch 1 starts at base_lr (t = 0); step() is called at the end of each epoch.
    """

    def __init__(
        self,
        optimizer: _ManualOptimizerBase | Any,
        t_max: int,
        eta_min: float = 0.0,
    ) -> None:
        self.optimizer = optimizer
        self.t_max = max(1, int(t_max))
        self.eta_min = float(eta_min)
        self.base_lrs = [float(g.get("initial_lr", g["lr"])) for g in optimizer.param_groups]
        self.last_epoch = 0

    def step(self) -> None:
        """Advance one epoch and update learning rates according to cosine annealing."""
        self.last_epoch += 1
        t = self.last_epoch
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = self.eta_min + 0.5 * (base_lr - self.eta_min) * (
                1.0 + math.cos(math.pi * t / self.t_max)
            )
