"""Generate cross-generator test set (2,000 SD-Turbo fakes + 2,000 CIFAKE test reals)."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import load_config, seed_everything
from spai_mini.utils import resolve_device

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def main() -> None:
    local_default = Path("weights/sd_turbo_local")
    default_model_id = str(local_default) if local_default.exists() else "stabilityai/sd-turbo"
    parser = argparse.ArgumentParser(description="Generate SD-Turbo cross-generator test set.")
    parser.add_argument("--config", type=Path, default=Path("configs/detector_clean.yaml"))
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--model-id", type=str, default=default_model_id)
    parser.add_argument("--per-class", type=int, default=200, help="Fake images per CIFAR-10 class (200*10=2000).")
    parser.add_argument("--steps", type=int, default=2, help="SD-Turbo inference steps (1-4).")
    parser.add_argument("--batch-size", type=int, default=4, help="Generation batch size (fits 8GB VRAM in fp16).")
    parser.add_argument("--jpeg-quality", type=int, default=75, help="Match CIFAKE Q=75 JPEG format.")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    seed_everything(cfg.project.seed)
    device = resolve_device(cfg.project.device)

    try:
        from diffusers import AutoPipelineForText2Image
    except ImportError as exc:
        raise RuntimeError(
            "diffusers/transformers/accelerate are required for SD-Turbo generation. "
            "Install with: uv pip install diffusers transformers accelerate safetensors"
        ) from exc

    out_dir = Path(cfg.data.processed_dir) / "sdturbo"
    fake_dir = out_dir / "FAKE"
    real_dir = out_dir / "REAL"
    fake_dir.mkdir(parents=True, exist_ok=True)
    real_dir.mkdir(parents=True, exist_ok=True)

    total_fakes = args.per_class * len(CIFAR10_CLASSES)
    abs_root = ROOT.resolve()
    rel_fake_dir = fake_dir.resolve().relative_to(abs_root).as_posix()
    rel_real_dir = real_dir.resolve().relative_to(abs_root).as_posix()

    # Load pipeline with fp16 + attention/VAE slicing for 8 GB VRAM safety
    is_local = Path(args.model_id).exists()
    print(f"Loading {args.model_id} (local={is_local}) in fp16 on {device}...")
    try:
        pipe = AutoPipelineForText2Image.from_pretrained(
            args.model_id,
            torch_dtype=torch.float16,
            variant="fp16",
            local_files_only=is_local,
            safety_checker=None,
        )
    except Exception:
        pipe = AutoPipelineForText2Image.from_pretrained(
            args.model_id,
            torch_dtype=torch.float16,
            local_files_only=is_local,
            safety_checker=None,
        )
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)

    generator = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(cfg.project.seed)

    rows: list[dict[str, str | int]] = []
    idx = 0
    pbar = tqdm(total=total_fakes, desc="Generating SD-Turbo (512->32 bicubic)")
    for cls_name in CIFAR10_CLASSES:
        prompt = f"a photo of a {cls_name}"
        generated = 0
        while generated < args.per_class:
            bs = min(args.batch_size, args.per_class - generated)
            out = pipe(
                prompt=[prompt] * bs,
                num_inference_steps=args.steps,
                guidance_scale=0.0,
                height=512,
                width=512,
                generator=generator,
            )
            for img in out.images:
                import hashlib
                tag=hashlib.sha256(str((args.model_id,args.steps,cfg.project.seed,args.jpeg_quality,args.batch_size,args.per_class)).encode()).hexdigest()[:12]
                fname = f"{tag}_{idx:04d}_{cls_name}.jpg"
                dst = fake_dir / fname
                if not dst.exists():
                    img_32 = img.convert("RGB").resize((32, 32), resample=Image.Resampling.BICUBIC)
                    img_32.save(dst, format="JPEG", quality=args.jpeg_quality)
                rows.append(
                    {
                        "path": f"{rel_fake_dir}/{fname}",
                        "label": 1,
                        "split": "test",
                        "source": "sdturbo",
                    }
                )
                idx += 1
                generated += 1
                pbar.update(1)
    pbar.close()

    # Free GPU memory cleanly
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Pair with `total_fakes` randomly sampled CIFAKE test real images
    test_csv = Path(cfg.data.csv_dir) / "test.csv"
    with test_csv.open("r", newline="", encoding="utf-8") as f:
        test_reals = [r for r in csv.DictReader(f) if int(r["label"]) == 0]

    rng = np.random.default_rng(cfg.project.seed)
    chosen_idx = rng.choice(len(test_reals), size=min(total_fakes, len(test_reals)), replace=False)
    for r_i, sample_idx in enumerate(tqdm(chosen_idx, desc="Pairing CIFAKE test reals")):
        src = ROOT / test_reals[int(sample_idx)]["path"]
        fname = f"{r_i:04d}_{src.stem}.jpg"
        dst = real_dir / fname
        if not dst.exists():
            shutil.copy2(src, dst)
        rows.append(
            {
                "path": f"{rel_real_dir}/{fname}",
                "label": 0,
                "split": "test",
                "source": "cifake",
            }
        )

    out_csv = Path(cfg.data.csv_dir) / "test_sdturbo.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "source"])
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Cross-generator set ready: {out_csv} (total={len(rows)}, "
        f"real={sum(r['label'] == 0 for r in rows)}, fake={sum(r['label'] == 1 for r in rows)})"
    )


if __name__ == "__main__":
    main()
