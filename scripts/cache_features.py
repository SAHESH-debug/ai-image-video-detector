"""Precompute and cache frozen-backbone spectral features (s, f_last) for fast clean training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import load_config, seed_everything
from spai_mini.datasets import build_dataloader
from spai_mini.heads import extract_spectral_features
from spai_mini.utils import load_checkpoint, resolve_device, setup_amp
from spai_mini.vit_tiny import build_tiny_vit


@torch.no_grad()
def extract_split_features(
    backbone: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    r0: float,
    device: torch.device,
    amp_ctx_factory,
    desc: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (s, f_last, y) tensors across a DataLoader."""
    backbone.eval()
    all_s: list[torch.Tensor] = []
    all_f: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []

    for x, y in tqdm(loader, desc=desc):
        x = x.to(device, non_blocking=True)
        with amp_ctx_factory():
            s, f_last = extract_spectral_features(backbone, x, r0=r0, no_grad=True)
        all_s.append(s.float().cpu())
        all_f.append(f_last.float().cpu())
        all_y.append(y.long().cpu())

    return torch.cat(all_s, dim=0), torch.cat(all_f, dim=0), torch.cat(all_y, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache frozen TinyViT spectral features to disk.")
    parser.add_argument("--config", type=Path, default=Path("configs/detector_clean.yaml"))
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--cache-dir", type=Path, default=None, help="Output cache directory.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="CSV stems to cache.")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    if Path("verified/v1/train.csv").exists() and cfg.data.csv_dir=="data/csv":
        cfg.data.csv_dir="verified/v1"
    seed_everything(cfg.project.seed)
    device = resolve_device(cfg.project.device)
    amp_ctx_factory, _ = setup_amp(device, cfg.project.amp_dtype)

    backbone = build_tiny_vit(cfg, drop_path=0.0).to(device)
    if not cfg.train.random_backbone:
        load_checkpoint(cfg.train.backbone_checkpoint, backbone, map_location=device, strict=True)
        tag = f"{Path(cfg.train.backbone_checkpoint).stem}_r{cfg.model.r0:g}"
    else:
        tag = f"random_seed{cfg.project.seed}_r{cfg.model.r0:g}"

    out_dir = args.cache_dir or (Path(cfg.data.processed_dir) / "feature_cache" / tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = Path(cfg.data.csv_dir)

    from spai_mini.provenance import feature_key
    key=feature_key(ROOT,cfg)
    for split_name in args.splits:
        csv_path = csv_dir / f"{split_name}.csv"
        if not csv_path.exists():
            print(f"Skipping missing CSV: {csv_path}")
            continue
        loader = build_dataloader(
            csv_path,
            cfg,
            mode="eval",
            batch_size=cfg.train.batch_size,
            shuffle=False,
        )
        s, f_last, y = extract_split_features(
            backbone,
            loader,
            r0=cfg.model.r0,
            device=device,
            amp_ctx_factory=amp_ctx_factory,
            desc=f"Caching {split_name} (r0={cfg.model.r0:g})",
        )
        out_file = out_dir / f"{split_name}.pt"
        torch.save({"s": s, "f_last": f_last, "y": y, "r0": cfg.model.r0,"cache_key":key}, out_file)
        print(f"Saved {split_name}: s={tuple(s.shape)}, f={tuple(f_last.shape)} -> {out_file}")


if __name__ == "__main__":
    main()
