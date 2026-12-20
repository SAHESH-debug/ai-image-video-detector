"""Stage 0 tests for config loading, CLI overrides, seeding, and AMP setup."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from spai_mini.config import Config, load_config, parse_config_args, seed_everything
from spai_mini.utils import MetricLogger, load_checkpoint, resolve_device, save_checkpoint, setup_amp


def test_load_default_configs() -> None:
    """Verify all shipped YAML configs load cleanly into typed dataclasses."""
    config_paths = [
        Path("configs/mfm_pretrain.yaml"),
        Path("configs/detector_clean.yaml"),
        Path("configs/detector_robust.yaml"),
        Path("configs/baselines/cnn.yaml"),
        Path("configs/baselines/vit_sup.yaml"),
    ]
    for path in config_paths:
        cfg = load_config(path)
        assert isinstance(cfg, Config)
        assert cfg.data.num_workers == 4
        assert cfg.data.image_size == 32


def test_cli_overrides() -> None:
    """Verify dot-notation overrides update nested dataclass fields with proper types."""
    cfg, _ = parse_config_args(
        argv=[
            "--config",
            "configs/detector_clean.yaml",
            "--override",
            "data.num_workers=0",
            "train.lr=5e-4",
            "model.use_context=false",
            "mfm.betas=[0.9, 0.99]",
        ]
    )
    assert cfg.data.num_workers == 0
    assert cfg.train.lr == pytest.approx(5e-4)
    assert cfg.model.use_context is False
    assert cfg.mfm.betas == (0.9, 0.99)


def test_unknown_key_raises() -> None:
    """Unknown config keys must fail loudly instead of being silently ignored."""
    with pytest.raises(KeyError):
        load_config(overrides=["train.nonexistent_flag=123"])


def test_seed_everything_deterministic() -> None:
    """Verify torch RNG produces identical tensors after re-seeding."""
    seed_everything(42)
    a = torch.randn(4, 4)
    seed_everything(42)
    b = torch.randn(4, 4)
    assert torch.equal(a, b)


def test_amp_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify AMP context factory and checkpoint save/load round-trip."""
    device = resolve_device("cuda")
    amp_ctx, scaler = setup_amp(device, "bfloat16")
    with amp_ctx():
        x = torch.randn(2, 3, device=device)
        assert x.shape == (2, 3)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        assert scaler is None

    model = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = save_checkpoint(tmp_path / "test.pt", model, opt, epoch=3, best_metric=0.95)

    model2 = torch.nn.Linear(4, 2)
    payload = load_checkpoint(ckpt_path, model2)
    assert payload["epoch"] == 3
    assert payload["best_metric"] == pytest.approx(0.95)
    assert torch.equal(model.weight, model2.weight)


def test_metric_logger(tmp_path: Path) -> None:
    """Verify MetricLogger writes valid CSV rows."""
    logger = MetricLogger(tmp_path / "logs")
    logger.log(1, {"loss": 0.5, "val_auc": 0.85})
    logger.log(2, {"loss": 0.3, "val_auc": 0.91})
    logger.close()
    csv_text = (tmp_path / "logs" / "history.csv").read_text(encoding="utf-8")
    assert "step,loss,val_auc" in csv_text
    assert "2,0.3,0.91" in csv_text
