"""Stage 6: Run ablations (a)-(f), r0 sweep, and Calculus-4 AdamW vs SGD comparison."""

from __future__ import annotations

import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import functional as TF
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import load_config, parse_config_args, seed_everything
from spai_mini.heads import extract_spectral_features
from spai_mini.utils import load_checkpoint, resolve_device, setup_amp
from spai_mini.vit_tiny import build_tiny_vit


def _read_one_tensor(args: tuple[dict[str, str], Path, int]) -> tuple[torch.Tensor, int]:
    row, root_dir, image_size = args
    with Image.open(root_dir / row["path"]) as im:
        rgb = im.convert("RGB")
        if rgb.size != (image_size, image_size):
            rgb = rgb.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
        return TF.pil_to_tensor(rgb), int(row["label"])


def load_split_u8(csv_path: Path, image_size: int, workers: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Load all images in a split CSV once into uint8 RAM tensors for multi-r0 feature caching."""
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    tasks = [(r, ROOT, image_size) for r in rows]
    imgs: list[torch.Tensor] = []
    labels: list[int] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for t, y in tqdm(pool.map(_read_one_tensor, tasks), total=len(tasks), desc=f"Loading {csv_path.stem}"):
            imgs.append(t)
            labels.append(y)
    return torch.stack(imgs, dim=0), torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def cache_from_ram(
    backbone: torch.nn.Module,
    splits_data: dict[str, tuple[torch.Tensor, torch.Tensor]],
    r0: float,
    out_dir: Path,
    batch_size: int,
    device: torch.device,
    amp_ctx_factory,
) -> None:
    """Extract and save (s, f_last, y) from RAM-cached uint8 images if not already cached."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if all((out_dir / f"{s}.pt").exists() for s in splits_data):
        print(f"Cache already exists in {out_dir}, skipping extraction.")
        return

    backbone.eval()
    for split_name, (imgs_u8, labels) in splits_data.items():
        out_file = out_dir / f"{split_name}.pt"
        if out_file.exists():
            continue
        loader = DataLoader(TensorDataset(imgs_u8, labels), batch_size=batch_size, shuffle=False, num_workers=0)
        all_s: list[torch.Tensor] = []
        all_f: list[torch.Tensor] = []
        all_y: list[torch.Tensor] = []
        for x_u8, y in tqdm(loader, desc=f"Extracting {split_name} (r0={r0:g})", leave=False):
            x = x_u8.to(device, non_blocking=True).float() / 255.0
            with amp_ctx_factory():
                s, f_last = extract_spectral_features(backbone, x, r0=r0, no_grad=True)
            all_s.append(s.float().cpu())
            all_f.append(f_last.float().cpu())
            all_y.append(y.long().cpu())

        torch.save(
            {
                "s": torch.cat(all_s, dim=0),
                "f_last": torch.cat(all_f, dim=0),
                "y": torch.cat(all_y, dim=0),
                "r0": r0,
            },
            out_file,
        )
        print(f"Cached {split_name} (r0={r0:g}) -> {out_file}")


def run_train_detector(overrides: list[str]) -> None:
    """Invoke scripts/train_detector.py with configs/detector_clean.yaml + overrides."""
    cmd = [
        sys.executable,
        "scripts/train_detector.py",
        "--config",
        "configs/detector_clean.yaml",
        "--override",
        *overrides,
    ]
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def generate_stage6_figures_and_table(results_dir: Path, runs_dir: Path, cache_dir: Path) -> None:
    """Generate ablation Markdown table, r0 sweep plot, AdamW vs SGD curves, and similarity dist."""
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ablation Markdown table from results/metrics.csv
    metrics_df = pd.read_csv(results_dir / "metrics.csv")
    clean_df = metrics_df[metrics_df["test_set"] == "clean"].copy()
    ablation_order = [
        "detector_clean",
        "detector_robust",
        "ablation_random_backbone",
        "ablation_sim_only",
        "ablation_ctx_only",
        "ablation_r0_4",
        "ablation_r0_6",
        "ablation_r0_10",
        "ablation_r0_12",
        "ablation_opt_sgd_lr1e3",
        "ablation_opt_sgd_lr1e2",
    ]
    sub = clean_df[clean_df["model"].isin(ablation_order)].copy()
    sub["sort_idx"] = sub["model"].apply(lambda m: ablation_order.index(m))
    sub = sub.sort_values("sort_idx")

    lines = [
        "# Stage 6: Ablation & Optimizer Study (Clean CIFAKE Test, n = 20,000)",
        "",
        "| Model / Variant | ROC-AUC (95% CI) | AP | Acc@0.5 | Acc@val | TPR@FPR≈5% |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in sub.iterrows():
        lines.append(
            f"| `{r['model']}` | **{r['roc_auc']:.4f}** `[{r['auc_ci_low']:.4f}, {r['auc_ci_high']:.4f}]` | "
            f"{r['ap']:.4f} | {r['acc_05']:.4f} | {r['acc_tuned']:.4f} | {r['tpr_at_fpr5']:.4f} |"
        )
    (results_dir / "ablation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. r0 sweep figure
    r0_models = [
        (4, "ablation_r0_4"),
        (6, "ablation_r0_6"),
        (8, "detector_clean"),
        (10, "ablation_r0_10"),
        (12, "ablation_r0_12"),
    ]
    r_vals, aucs, accs = [], [], []
    for r0, name in r0_models:
        row = clean_df[clean_df["model"] == name]
        if not row.empty:
            r_vals.append(r0)
            aucs.append(float(row.iloc[0]["roc_auc"]))
            accs.append(float(row.iloc[0]["acc_05"]))
    if r_vals:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(r_vals, aucs, marker="o", linewidth=2, label="ROC-AUC")
        ax.plot(r_vals, accs, marker="s", linewidth=2, label="Accuracy@0.5")
        ax.set_xticks(r_vals)
        ax.set_xlabel("Cutoff Radius r0 (Nyquist = 16)")
        ax.set_ylabel("Clean Test Score")
        ax.set_title("Ablation (e): Sensitivity to Spectral Cutoff Radius r0")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "ablation_r0_sweep.png", dpi=180)
        plt.close(fig)

    # 3. Calculus-4: AdamW vs SGD+momentum loss & val_auc curves
    opt_runs = [
        ("AdamW (lr=1e-3)", runs_dir / "detector_clean" / "history.csv"),
        ("SGD+momentum (lr=1e-3)", runs_dir / "ablation_opt_sgd_lr1e3" / "history.csv"),
        ("SGD+momentum (lr=1e-2)", runs_dir / "ablation_opt_sgd_lr1e2" / "history.csv"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, hist_path in opt_runs:
        if hist_path.exists():
            hdf = pd.read_csv(hist_path)
            axes[0].plot(hdf["step"], hdf["train_loss"], marker=".", label=label)
            axes[1].plot(hdf["step"], hdf["val_auc"], marker=".", label=label)
    axes[0].set_title("Train BCE Loss (AdamW vs SGD)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_title("Validation ROC-AUC (AdamW vs SGD)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val ROC-AUC")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.suptitle("Calculus-4: Optimizer Comparison on Detector Head", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "calculus4_adamw_vs_sgd.png", dpi=180)
    plt.close(fig)

    # 4. Per-layer spectral similarity distributions (Real vs Fake) on val.pt (r0=8)
    val_pt = cache_dir / "val.pt"
    if val_pt.exists():
        d = torch.load(val_pt, map_location="cpu", weights_only=True)
        s = d["s"].numpy()  # (10000, 18) = 6 layers x 3 pairs
        y = d["y"].numpy()
        pair_names = ["cos(orig, low)", "cos(orig, high)", "cos(low, high)"]
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for layer_idx in range(6):
            ax = axes[layer_idx // 3, layer_idx % 3]
            base = layer_idx * 3
            real_vals = [s[y == 0, base + k] for k in range(3)]
            fake_vals = [s[y == 1, base + k] for k in range(3)]
            positions = np.arange(3)
            vp_r = ax.violinplot(real_vals, positions=positions - 0.16, widths=0.28, showmeans=True)
            vp_f = ax.violinplot(fake_vals, positions=positions + 0.16, widths=0.28, showmeans=True)
            for b in vp_r["bodies"]:
                b.set_facecolor("tab:blue")
                b.set_alpha(0.55)
            for b in vp_f["bodies"]:
                b.set_facecolor("tab:orange")
                b.set_alpha(0.55)
            ax.set_xticks(positions)
            ax.set_xticklabels(pair_names, fontsize=8)
            ax.set_title(f"Block {layer_idx + 1}")
            ax.set_ylim(-0.2, 1.05)
            ax.grid(True, alpha=0.25)
            if layer_idx == 0:
                ax.plot([], [], color="tab:blue", linewidth=6, alpha=0.6, label="Real (0)")
                ax.plot([], [], color="tab:orange", linewidth=6, alpha=0.6, label="Fake (1)")
                ax.legend(fontsize=8)
        fig.suptitle("Per-Layer Spectral Reconstruction Similarity Distributions (Val Set, r0=8)", fontsize=12)
        fig.tight_layout()
        fig.savefig(fig_dir / "per_layer_similarity_dist.png", dpi=180)
        plt.close(fig)


def main() -> None:
    cfg, _ = parse_config_args("Run Stage 6 ablations and optimizer comparison")
    seed_everything(cfg.project.seed)

    device = resolve_device(cfg.project.device)
    amp_ctx_factory, _ = setup_amp(device, cfg.project.amp_dtype)
    csv_dir = Path(cfg.data.csv_dir)
    cache_root = Path(cfg.data.processed_dir) / "feature_cache"

    # Determine which caches are missing before loading raw images into RAM
    needed_configs = [
        ("random", f"random_seed{cfg.project.seed}_r8", 8.0),
        ("mfm", "mfm_tinyvit_r4", 4.0),
        ("mfm", "mfm_tinyvit_r6", 6.0),
        ("mfm", "mfm_tinyvit_r10", 10.0),
        ("mfm", "mfm_tinyvit_r12", 12.0),
    ]
    missing = [
        item for item in needed_configs
        if not all((cache_root / item[1] / f"{s}.pt").exists() for s in ("train", "val", "test"))
    ]

    if missing:
        workers = max(4, cfg.data.num_workers * 2)
        splits_data = {
            "train": load_split_u8(csv_dir / "train.csv", cfg.data.image_size, workers=workers),
            "val": load_split_u8(csv_dir / "val.csv", cfg.data.image_size, workers=workers),
            "test": load_split_u8(csv_dir / "test.csv", cfg.data.image_size, workers=workers),
        }

        if any(item[0] == "random" for item in missing):
            seed_everything(cfg.project.seed)
            rand_vit = build_tiny_vit(cfg, drop_path=0.0).to(device)
            cache_from_ram(
                rand_vit,
                splits_data,
                r0=8.0,
                out_dir=cache_root / f"random_seed{cfg.project.seed}_r8",
                batch_size=cfg.train.batch_size,
                device=device,
                amp_ctx_factory=amp_ctx_factory,
            )

        mfm_missing = [item for item in missing if item[0] == "mfm"]
        if mfm_missing:
            mfm_vit = build_tiny_vit(cfg, drop_path=0.0).to(device)
            load_checkpoint(cfg.train.backbone_checkpoint, mfm_vit, map_location=device, strict=True)
            for _, tag, r0 in mfm_missing:
                cache_from_ram(
                    mfm_vit,
                    splits_data,
                    r0=r0,
                    out_dir=cache_root / tag,
                    batch_size=cfg.train.batch_size,
                    device=device,
                    amp_ctx_factory=amp_ctx_factory,
                )

    # Run all ablations (a)-(e) and SGD optimizer comparison
    ablation_runs = [
        # (a) randomly initialized frozen TinyViT (no MFM)
        ["project.experiment_name=ablation_random_backbone", "train.random_backbone=true"],
        # (b) similarity features s only
        ["project.experiment_name=ablation_sim_only", "model.use_similarity=true", "model.use_context=false"],
        # (c) context features c only
        ["project.experiment_name=ablation_ctx_only", "model.use_similarity=false", "model.use_context=true"],
        # (e) sweep r0 in {4, 6, 10, 12} (r0=8 is detector_clean)
        ["project.experiment_name=ablation_r0_4", "model.r0=4.0"],
        ["project.experiment_name=ablation_r0_6", "model.r0=6.0"],
        ["project.experiment_name=ablation_r0_10", "model.r0=10.0"],
        ["project.experiment_name=ablation_r0_12", "model.r0=12.0"],
        # Calculus-4: AdamW vs SGD+momentum
        ["project.experiment_name=ablation_opt_sgd_lr1e3", "train.optimizer=sgd", "train.lr=0.001"],
        ["project.experiment_name=ablation_opt_sgd_lr1e2", "train.optimizer=sgd", "train.lr=0.01"],
    ]

    for overrides in ablation_runs:
        run_train_detector(overrides)

    generate_stage6_figures_and_table(
        Path(cfg.project.results_dir),
        Path(cfg.project.runs_dir),
        cache_root / "mfm_tinyvit_r8",
    )
    print("\nStage 6 ablations complete! Saved results/ablation_table.md and Stage 6 figures.")


if __name__ == "__main__":
    main()
