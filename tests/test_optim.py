"""Step 2 parity tests for hand-written BCEWithLogitsLoss, AdamW, SGD+momentum, and LR schedulers."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision.transforms import functional as TF

from spai_mini.config import load_config
from spai_mini.heads import build_spai_detector
from spai_mini.optim import (
    CosineScheduler,
    ManualAdamW,
    ManualSGD,
    WarmupCosineScheduler,
    bce_with_logits_manual,
)
from spai_mini.utils import load_checkpoint, save_checkpoint


def test_bce_with_logits_parity_and_gradients() -> None:
    """Compare manual numerically stable BCE-with-logits and gradients against torch.nn.BCEWithLogitsLoss."""
    torch.manual_seed(42)
    builtin = nn.BCEWithLogitsLoss()

    # Standard batch + extreme logits [-80, 80] testing overflow safety
    z_vals = torch.cat([torch.randn(128) * 5.0, torch.tensor([-80.0, -25.0, 0.0, 25.0, 80.0])])
    y_vals = torch.randint(0, 2, size=z_vals.shape, dtype=torch.float32)

    z_man = z_vals.clone().requires_grad_(True)
    z_ref = z_vals.clone().requires_grad_(True)

    loss_man = bce_with_logits_manual(z_man, y_vals)
    loss_ref = builtin(z_ref, y_vals)
    loss_diff = float(torch.abs(loss_man - loss_ref))
    assert loss_diff <= 1e-6

    loss_man.backward()
    loss_ref.backward()
    grad_diff = float(torch.max(torch.abs(z_man.grad - z_ref.grad)))
    assert grad_diff <= 1e-6


def test_adamw_and_sgd_parity_against_torch_optim(tmp_path: Path) -> None:
    """Compare ManualAdamW and ManualSGD updates over 20 steps (including multi-group + state_dict)."""
    torch.manual_seed(7)

    def _make_pair():
        p1_a = nn.Parameter(torch.randn(16, 8))
        p2_a = nn.Parameter(torch.randn(8))
        p1_b = nn.Parameter(p1_a.detach().clone())
        p2_b = nn.Parameter(p2_a.detach().clone())
        return (p1_a, p2_a), (p1_b, p2_b)

    # 1. ManualAdamW vs torch.optim.AdamW
    (a1, a2), (b1, b2) = _make_pair()
    opt_man = ManualAdamW(
        [{"params": [a1], "lr": 1e-3, "weight_decay": 0.05}, {"params": [a2], "lr": 2e-4, "weight_decay": 0.01}],
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    opt_ref = torch.optim.AdamW(
        [{"params": [b1], "lr": 1e-3, "weight_decay": 0.05}, {"params": [b2], "lr": 2e-4, "weight_decay": 0.01}],
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    for step in range(20):
        opt_man.zero_grad(set_to_none=True)
        opt_ref.zero_grad(set_to_none=True)
        g1 = torch.randn_like(a1)
        g2 = torch.randn_like(a2)
        a1.grad, b1.grad = g1.clone(), g1.clone()
        a2.grad, b2.grad = g2.clone(), g2.clone()
        opt_man.step()
        opt_ref.step()
        if step == 9:
            # Verify state_dict roundtrip via save_checkpoint / load_checkpoint
            dummy_mod = nn.Linear(4, 2)
            ckpt = save_checkpoint(tmp_path / "opt_ckpt.pt", dummy_mod, opt_man, epoch=10)
            load_checkpoint(ckpt, dummy_mod, opt_man)

    adamw_diff = max(float((a1 - b1).abs().max()), float((a2 - b2).abs().max()))
    assert adamw_diff <= 1e-6

    # 2. ManualSGD vs torch.optim.SGD (momentum=0.9, with weight_decay=0 and weight_decay=1e-4)
    for wd in (0.0, 1e-4):
        (s1a, s2a), (s1b, s2b) = _make_pair()
        sgd_man = ManualSGD([s1a, s2a], lr=0.01, momentum=0.9, weight_decay=wd)
        sgd_ref = torch.optim.SGD([s1b, s2b], lr=0.01, momentum=0.9, weight_decay=wd)
        for _ in range(20):
            sgd_man.zero_grad()
            sgd_ref.zero_grad()
            g1, g2 = torch.randn_like(s1a), torch.randn_like(s2a)
            s1a.grad, s1b.grad = g1.clone(), g1.clone()
            s2a.grad, s2b.grad = g2.clone(), g2.clone()
            sgd_man.step()
            sgd_ref.step()
        sgd_diff = max(float((s1a - s1b).abs().max()), float((s2a - s2b).abs().max()))
        assert sgd_diff <= 1e-6


def test_lr_schedulers_parity() -> None:
    """Compare CosineScheduler and WarmupCosineScheduler against torch.optim.lr_scheduler."""
    p_a = nn.Parameter(torch.zeros(4))
    p_b = nn.Parameter(torch.zeros(4))

    # 1. CosineScheduler vs CosineAnnealingLR (30 epochs, 2 param groups)
    opt_a = ManualAdamW([{"params": [p_a], "lr": 1e-3}, {"params": [p_b], "lr": 1e-5}])
    p_c, p_d = nn.Parameter(torch.zeros(4)), nn.Parameter(torch.zeros(4))
    opt_b = torch.optim.AdamW([{"params": [p_c], "lr": 1e-3}, {"params": [p_d], "lr": 1e-5}])

    sched_a = CosineScheduler(opt_a, t_max=30, eta_min=1e-6)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=30, eta_min=1e-6)
    for _ in range(30):
        assert opt_a.param_groups[0]["lr"] == pytest.approx(opt_b.param_groups[0]["lr"], abs=1e-12)
        assert opt_a.param_groups[1]["lr"] == pytest.approx(opt_b.param_groups[1]["lr"], abs=1e-12)
        opt_b.step()
        sched_a.step()
        sched_b.step()

    # 2. WarmupCosineScheduler vs LambdaLR (200 epochs, 10 warmup)
    p_m = nn.Parameter(torch.zeros(4))
    p_r = nn.Parameter(torch.zeros(4))
    opt_m = ManualAdamW([p_m], lr=1e-3)
    opt_r = torch.optim.AdamW([p_r], lr=1e-3)
    sched_m = WarmupCosineScheduler(opt_m, total_epochs=200, warmup_epochs=10, min_lr=1e-6)

    min_ratio = 1e-6 / 1e-3

    def _ref_lambda(ep: int) -> float:
        if ep < 10:
            return float(ep + 1) / 10.0
        progress = (ep - 10) / 190.0
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched_r = torch.optim.lr_scheduler.LambdaLR(opt_r, _ref_lambda)
    for _ in range(200):
        assert opt_m.param_groups[0]["lr"] == pytest.approx(opt_r.param_groups[0]["lr"], abs=1e-12)
        opt_r.step()
        sched_m.step()
        sched_r.step()


def test_checkpoint_256_real_images_bce_and_step_parity() -> None:
    """Rule 2 check: verify loaded checkpoint BCE loss (<=1e-6) and 1-step AdamW parity on 256 real images."""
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

    imgs = []
    for r in rows:
        with Image.open(Path(".") / r["path"]) as im:
            imgs.append(TF.to_tensor(im.convert("RGB")))
    x = torch.stack(imgs, dim=0)
    y = torch.zeros(256, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = x.to(device)
    y = y.to(device)
    builtin_bce = nn.BCEWithLogitsLoss()

    for name, cfg_path, ckpt_path in [
        ("detector_clean", "configs/detector_clean.yaml", "weights/detector_clean_best.pt"),
        ("detector_robust", "configs/detector_robust.yaml", "weights/detector_robust_best.pt"),
    ]:
        if not Path(ckpt_path).exists():
            pytest.skip(f"Checkpoint {ckpt_path} not present")
        cfg = load_config(cfg_path)
        det_a = build_spai_detector(cfg, load_backbone_weights=False).to(device)
        load_checkpoint(ckpt_path, det_a, map_location=device, strict=True)
        det_b = build_spai_detector(cfg, load_backbone_weights=False).to(device)
        load_checkpoint(ckpt_path, det_b, map_location=device, strict=True)
        det_a.eval()
        det_b.eval()

        with torch.no_grad():
            logits_ref = det_a(x)
        # Forward + backward on head only to test BCE + optimizer step parity cleanly
        logits_man = det_a(x)
        logits_builtin = det_b(x)
        logit_diff = float((logits_man - logits_ref).abs().max())

        loss_man = bce_with_logits_manual(logits_man, y)
        loss_builtin = builtin_bce(logits_builtin, y)
        loss_diff = float(torch.abs(loss_man - loss_builtin))

        opt_man = ManualAdamW(det_a.head.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        opt_ref = torch.optim.AdamW(det_b.head.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        opt_man.zero_grad()
        opt_ref.zero_grad()
        loss_man.backward()
        loss_builtin.backward()
        opt_man.step()
        opt_ref.step()

        weight_step_diff = max(
            float((p_a - p_b).abs().max())
            for p_a, p_b in zip(det_a.head.parameters(), det_b.head.parameters())
        )
        print(
            f"\n[{name} 256-real Step 2 parity] "
            f"logit_diff={logit_diff:.3e} | bce_loss_diff={loss_diff:.3e} | head_adamw_step_diff={weight_step_diff:.3e}"
        )
        assert logit_diff == 0.0
        assert loss_diff <= 1e-6
        assert weight_step_diff <= 1e-6
