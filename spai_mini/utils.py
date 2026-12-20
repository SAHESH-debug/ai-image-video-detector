"""Shared utilities: device selection, native PyTorch AMP, logging, and checkpointing."""

from __future__ import annotations

import csv
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch.utils.tensorboard import SummaryWriter


def resolve_device(requested: str = "cuda") -> torch.device:
    """Resolve requested device, falling back cleanly to CPU if CUDA is unavailable."""
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    return torch.device("cpu")


def setup_amp(device: torch.device, amp_dtype: str = "bfloat16") -> tuple[Any, torch.amp.GradScaler | None]:
    """Configure native PyTorch AMP without NVIDIA APEX.

    Returns:
        (autocast_context_factory, grad_scaler_or_none)
        Uses torch.autocast("cuda", dtype=torch.bfloat16) on supported GPUs (e.g., RTX 4060).
        Falls back to float16 + GradScaler if bfloat16 is unsupported, or no-op on CPU/none.
    """
    if device.type != "cuda" or amp_dtype.lower() == "none":
        return (lambda: nullcontext()), None

    if amp_dtype.lower() == "bfloat16" and torch.cuda.is_bf16_supported():
        return (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)), None

    # Fallback to fp16 with GradScaler
    scaler = torch.amp.GradScaler("cuda")
    return (lambda: torch.autocast(device_type="cuda", dtype=torch.float16)), scaler


class MetricLogger:
    """Dual CSV + TensorBoard logger for training and validation curves."""

    def __init__(self, log_dir: str | Path, filename: str = "history.csv") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / filename
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self._fieldnames: list[str] | None = None

    def log(self, step: int, metrics: dict[str, float]) -> None:
        """Write one row to CSV and log each scalar to TensorBoard."""
        row: dict[str, Any] = {"step": step, **metrics}
        for key, val in metrics.items():
            self.writer.add_scalar(key, val, step)

        write_header = not self.csv_path.exists()
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def close(self) -> None:
        """Flush and close TensorBoard writer."""
        self.writer.flush()
        self.writer.close()


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Any | None = None,
    epoch: int = 0,
    best_metric: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save model/optimizer state dict to disk using pathlib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "best_metric": best_metric,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if extra:
        payload["extra"] = extra
    staged=out_path.with_suffix(out_path.suffix+".partial")
    torch.save(payload, staged)
    staged.replace(out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Any | None = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Load checkpoint payload into model (and optionally optimizer)."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    state = payload["model_state"] if "model_state" in payload else payload
    model.load_state_dict(state, strict=strict)
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return payload
