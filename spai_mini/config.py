"""Configuration management (YAML -> dataclass), CLI overrides, and reproducibility seeding."""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml


@dataclass
class ProjectConfig:
    """Global project, device, and path configuration."""

    experiment_name: str = "mini_spai_default"
    seed: int = 42
    device: str = "cuda"
    amp_dtype: str = "bfloat16"  # "bfloat16", "float16", or "none"
    weights_dir: str = "weights"
    results_dir: str = "results"
    runs_dir: str = "runs"


@dataclass
class DataConfig:
    """Dataset paths, splits, and DataLoader settings."""

    raw_cifake_dir: str = "data/raw/cifake"
    processed_dir: str = "data/processed"
    csv_dir: str = "data/csv"
    csv_prefix: str = ""
    image_size: int = 32
    crop_mode: str = "native"  # "native" or "resize"
    crops_per_image: int = 2
    bank_dir: str = "data/crop_bank"
    mfm_filler_bank_dir: str = "data/mfm_filler_bank"
    mfm_filler_max: int = 0  # 0 = all train reals
    val_fraction: float = 0.1
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    use_imagenet32: bool = False
    imagenet32_dir: str = "data/raw/imagenet32"


@dataclass
class AugConfig:
    """Label-independent preprocessing, spatial degradation, and band-limit settings."""

    reencode_p_jpeg: float = 0.5
    reencode_p_h264: float = 0.2
    blur_p: float = 0.3
    sharpen_p: float = 0.3
    brightness_jitter: float = 0.12
    contrast_jitter: float = 0.10
    bandlimit_p: float = 0.5
    bandlimit_r_range: tuple[float, float] = (16.0, 32.0)


@dataclass
class ModelConfig:
    """TinyViT backbone and SPAI-style detector head parameters."""

    in_channels: int = 3
    patch_size: int = 4
    embed_dim: int = 192
    depth: int = 6
    num_heads: int = 3
    mlp_ratio: float = 4.0
    drop_path: float = 0.1
    r0: float = 8.0
    sim_mode: str = "pooled"  # "pooled" (v1 18-dim) or "per_patch" (v2 36-dim)
    context_dim: int = 64
    context_dropout: float = 0.0
    head_hidden_dim: int = 128
    head_dropout: float = 0.3
    use_similarity: bool = True
    use_context: bool = True


@dataclass
class MFMConfig:
    """Stage B1 Masked Frequency Modeling (MFM) pretraining parameters."""

    epochs: int = 200
    batch_size: int = 256
    lr: float = 1e-3
    min_lr: float = 1e-6
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_epochs: int = 10
    mask_radius_min: float = 4.0
    mask_radius_max: float = 12.0
    pixel_l1_weight: float = 0.0
    vis_every: int = 20
    checkpoint_out: str = "weights/mfm_tinyvit.pt"


@dataclass
class TrainConfig:
    """Stage B2 detector and baseline supervised training parameters."""

    epochs: int = 30
    batch_size: int = 256
    grad_accum_steps: int = 1
    lr: float = 1e-3
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # "adamw" or "sgd"
    momentum: float = 0.9
    early_stopping_patience: int = 5
    variant: str = "clean"  # "clean" or "robust"
    backbone_checkpoint: str = "weights/mfm_tinyvit.pt"
    random_backbone: bool = False
    partial_finetune: bool = False
    finetune_blocks: int = 2
    finetune_lr: float = 1e-5
    baseline_arch: str = "cnn"  # "cnn" or "vit_sup"


@dataclass
class InferConfig:
    """Multi-crop native inference and calibrated three-way decision settings."""

    n_crops: int = 16
    agg: str = "trimmed_mean"
    thresholds_file: str = "weights/v2_detector_thresholds.json"
    uncertain_low: float = 0.3
    uncertain_high: float = 0.7
    uncertainty_margin: float | None = None


@dataclass
class Config:
    """Root configuration aggregating all sub-configurations."""

    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    aug: AugConfig = field(default_factory=AugConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mfm: MFMConfig = field(default_factory=MFMConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    infer: InferConfig = field(default_factory=InferConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


def _update_dataclass(instance: Any, updates: dict[str, Any]) -> Any:
    """Recursively update a dataclass instance from a nested dictionary."""
    valid_fields = {f.name: f for f in fields(instance)}
    for key, value in updates.items():
        if key not in valid_fields:
            raise KeyError(f"Unknown configuration key '{key}' in {type(instance).__name__}")
        current = getattr(instance, key)
        if is_dataclass(current) and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            if isinstance(current, tuple) and isinstance(value, list):
                value = tuple(value)
            setattr(instance, key, value)
    return instance


def _apply_dot_override(cfg: Config, override_expr: str) -> None:
    """Apply a single `section.key=value` override expression to Config."""
    if "=" not in override_expr:
        raise ValueError(f"Override '{override_expr}' must follow 'key=value' format.")
    key_path, raw_value = override_expr.split("=", 1)
    parts = key_path.strip().split(".")
    parsed_value = yaml.safe_load(raw_value)

    target: Any = cfg
    for part in parts[:-1]:
        if not hasattr(target, part):
            raise KeyError(f"Unknown config section '{part}' in '{key_path}'")
        target = getattr(target, part)
    leaf = parts[-1]
    if not hasattr(target, leaf):
        raise KeyError(f"Unknown config key '{leaf}' in '{key_path}'")
    current = getattr(target, leaf)
    if isinstance(current, bool) and isinstance(parsed_value, str):
        if parsed_value.lower() not in {"1","0","true","false","yes","no"}:
            raise ValueError("Invalid boolean value")
        parsed_value = parsed_value.lower() in {"1", "true", "yes"}
    elif isinstance(current, int) and not isinstance(current, bool) and isinstance(parsed_value, str):
        parsed_value = int(parsed_value)
    elif isinstance(current, float) and isinstance(parsed_value, (int, str)):
        parsed_value = float(parsed_value)
    elif isinstance(current, tuple) and isinstance(parsed_value, list):
        parsed_value = tuple(parsed_value)
    setattr(target, leaf, parsed_value)


def load_config(
    config_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> Config:
    """Load YAML config into typed dataclasses and apply optional dot-notation overrides."""
    cfg = Config()
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config YAML root must be a mapping, got {type(raw).__name__}")
        _update_dataclass(cfg, raw)

    if overrides:
        for expr in overrides:
            _apply_dot_override(cfg, expr)

    if cfg.train.optimizer.lower() not in {"adamw", "sgd"}:
        raise ValueError("Unknown train.optimizer, choose adamw or sgd")
    if cfg.data.image_size <= 0 or cfg.model.patch_size <= 0 or cfg.data.image_size % cfg.model.patch_size:
        raise ValueError("image_size must be a positive multiple of patch_size")
    if cfg.model.num_heads <= 0 or cfg.model.embed_dim % cfg.model.num_heads:
        raise ValueError("embed_dim must be divisible by num_heads")
    if cfg.data.crop_mode not in {"resize","native"} or cfg.infer.agg not in {"mean","median","trimmed_mean"}:
        raise ValueError("Invalid crop mode or aggregation")
    if cfg.infer.n_crops < 1 or cfg.train.grad_accum_steps < 1 or cfg.data.crops_per_image < 1:
        raise ValueError("Crop counts and gradient accumulation must be positive")
    if not 0 <= cfg.model.drop_path < 1:
        raise ValueError("drop_path must be in [0,1)")
    if not 0 <= cfg.infer.uncertain_low < cfg.infer.uncertain_high <= 1:
        raise ValueError("Invalid uncertainty bounds")
    for name in ("blur_p","sharpen_p","bandlimit_p","reencode_p_jpeg","reencode_p_h264"):
        if not 0 <= getattr(cfg.aug,name) <= 1:
            raise ValueError(f"Invalid probability: {name}")
    if cfg.aug.reencode_p_jpeg + cfg.aug.reencode_p_h264 > 1:
        raise ValueError("Combined re-encoding probability exceeds 1")
    return cfg


def parse_config_args(
    description: str = "mini-spai script",
    argv: Sequence[str] | None = None,
) -> tuple[Config, argparse.Namespace]:
    """Parse standard `--config` and `--override key=val` CLI arguments."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Optional config overrides in dot notation, e.g. data.num_workers=0 train.lr=5e-4",
    )
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        raise ValueError(f"Unrecognized arguments: {unknown}")
    cfg = load_config(args.config, overrides=args.override)
    return cfg, args


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU & CUDA) for reproducibility."""
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
