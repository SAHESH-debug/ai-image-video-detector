"""PyTorch Dataset and DataLoader utilities for mini-spai."""

from __future__ import annotations

import csv
import io
import json
import random
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms import functional as TF

from spai_mini.config import Config
from spai_mini.fft_utils import gaussian_blur_dft
from spai_mini.preprocess import apply_bandlimit_batch, degrade_stage, to_64

DatasetMode = Literal["eval", "clean", "robust", "mfm"]


def apply_pil_jpeg(img: Image.Image, quality: int) -> Image.Image:
    """Re-encode an RGB PIL image as JPEG in memory at `quality` (1..100)."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def apply_dft_gaussian_blur(img: Image.Image, sigma: float) -> Image.Image:
    """Apply frequency-domain 2D Gaussian blur of std `sigma` via `dft2` (no PIL ImageFilter)."""
    if sigma <= 0.0:
        return img
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)
    blurred = gaussian_blur_dft(x, sigma=float(sigma)).permute(1, 2, 0).numpy()
    out_u8 = np.clip(np.round(blurred * 255.0), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB")


def apply_pil_gaussian_blur(img: Image.Image, sigma: float) -> Image.Image:
    """Backward-compatible wrapper delegating to `apply_dft_gaussian_blur`."""
    return apply_dft_gaussian_blur(img, sigma=sigma)


class ImageCSVDataset(Dataset[tuple[torch.Tensor, int]]):
    """Dataset backed by a `path,label,split,source` CSV file.

    Returns tensors in [0.0, 1.0] (float32, C x H x W) so spectral filtering
    operates directly on linear [0, 1] pixel values, plus integer label (0=real, 1=fake).
    """

    def __init__(
        self,
        csv_path: str | Path,
        root_dir: str | Path = ".",
        mode: DatasetMode = "eval",
        image_size: int = 32,
        reals_only: bool = False,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.image_size = image_size
        self.reals_only = reals_only

        if not self.csv_path.exists():
            raise FileNotFoundError(f"Split CSV not found: {self.csv_path}")

        self.samples: list[tuple[Path, int, str]] = []
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                label = int(row["label"])
                if self.reals_only and label != 0:
                    raise ValueError(
                        f"Anti-leakage violation: non-real sample (label={label}) in {self.csv_path}"
                    )
                rel_path = Path(row["path"])
                full_path = rel_path if rel_path.is_absolute() else self.root_dir / rel_path
                self.samples.append((full_path, label, row.get("source", "unknown")))

        if not self.samples:
            raise RuntimeError(f"Empty dataset CSV: {self.csv_path}")

        self._mfm_crop = RandomResizedCrop(
            size=self.image_size,
            scale=(0.6, 1.0),
            ratio=(0.75, 1.3333),
            antialias=True,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _transform(self, img: Image.Image) -> torch.Tensor:
        if img.size != (self.image_size, self.image_size) and self.mode != "mfm":
            img = img.resize((self.image_size, self.image_size), resample=Image.Resampling.BICUBIC)

        if self.mode == "clean":
            if random.random() < 0.5:
                img = TF.hflip(img)
        elif self.mode == "robust":
            if random.random() < 0.5:
                img = TF.hflip(img)
            if random.random() < 0.5:
                img = apply_pil_jpeg(img, quality=random.randint(60, 100))
            if random.random() < 0.2:
                img = apply_dft_gaussian_blur(img, sigma=random.uniform(0.1, 1.0))
        elif self.mode == "mfm":
            img = self._mfm_crop(img)
            if random.random() < 0.5:
                img = TF.hflip(img)
        elif self.mode == "eval":
            pass
        else:
            raise ValueError(f"Unknown dataset mode: {self.mode}")

        return TF.to_tensor(img)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label, _ = self.samples[index]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            tensor = self._transform(rgb)
        return tensor, label


def build_dataloader(
    csv_path: str | Path,
    cfg: Config,
    mode: DatasetMode,
    batch_size: int,
    shuffle: bool,
    root_dir: str | Path = ".",
    reals_only: bool = False,
    drop_last: bool = False,
) -> DataLoader[tuple[torch.Tensor, int]]:
    """Construct a Windows-safe DataLoader with configurable num_workers (default 4)."""
    dataset = ImageCSVDataset(
        csv_path=csv_path,
        root_dir=root_dir,
        mode=mode,
        image_size=cfg.data.image_size,
        reals_only=reals_only,
    )
    num_workers = int(cfg.data.num_workers)
    use_persistent = bool(cfg.data.persistent_workers) and num_workers > 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=bool(cfg.data.pin_memory) and torch.cuda.is_available(),
        persistent_workers=use_persistent,
        drop_last=drop_last,
    )


class BankDataset(Dataset[tuple[torch.Tensor, int, int, int]]):
    """Dataset streaming uint8 64x64 crops from numpy.memmap with on-the-fly augmentations.

    Returns `(x, y, domain_id, generator_id)` where `x` is float32 [0, 1] CHW.
    Opens the underlying memmap lazily per worker so Windows DataLoader pickling is safe.
    """

    def __init__(
        self,
        bank_dir: str | Path,
        split: str = "train",
        train: bool = False,
        blur_p: float = 0.3,
        sharpen_p: float = 0.3,
        brightness_jitter: float = 0.12,
        contrast_jitter: float = 0.10,
        bandlimit_p: float = 0.0,
        bandlimit_r_range: tuple[float, float] = (16.0, 32.0),
    ) -> None:
        self.bank_dir = Path(bank_dir)
        self.split = str(split)
        self.train = bool(train)
        self.blur_p = float(blur_p)
        self.sharpen_p = float(sharpen_p)
        self.brightness_jitter = float(brightness_jitter)
        self.contrast_jitter = float(contrast_jitter)
        self.bandlimit_p = float(bandlimit_p)
        self.bandlimit_r_range = tuple(float(v) for v in bandlimit_r_range)

        info = json.loads((self.bank_dir / "bank_info.json").read_text(encoding="utf-8"))
        self.memmap_path = self.bank_dir / info["memmap_file"]
        self.shape = tuple(int(v) for v in info["shape"])
        self._mm: np.memmap | None = None

        full_meta = pd.read_csv(self.bank_dir / "meta.csv")
        sub = full_meta[full_meta["split"].astype(str) == self.split].reset_index(drop=True)
        verified = Path("verified/v2/selection.csv")
        if self.split == "val" and verified.exists() and self.bank_dir.resolve()==Path("data/crop_bank").resolve():
            selection = pd.read_csv(verified)
            sub = sub[sub.path.isin(selection.path)].reset_index(drop=True)
            if set(sub.path)!=set(selection.path):
                raise ValueError("Stale crop bank. Rebuild it for the current data.")
        if len(sub) == 0:
            raise RuntimeError(f"Empty BankDataset split='{self.split}' under {self.bank_dir}")
        self.meta_df = sub

        domains = sorted(full_meta["domain"].astype(str).unique().tolist())
        generators = sorted(full_meta["generator"].astype(str).unique().tolist())
        self.domain_to_id = {d: i for i, d in enumerate(domains)}
        self.id_to_domain = {i: d for d, i in self.domain_to_id.items()}
        self.generator_to_id = {g: i for i, g in enumerate(generators)}
        self.id_to_generator = {i: g for g, i in self.generator_to_id.items()}

        self.bank_indices = sub["bank_index"].to_numpy(dtype=np.int64)
        self.labels = sub["label"].to_numpy(dtype=np.int64)
        self.domain_ids = np.array(
            [self.domain_to_id[str(d)] for d in sub["domain"]], dtype=np.int64
        )
        self.generator_ids = np.array(
            [self.generator_to_id[str(g)] for g in sub["generator"]], dtype=np.int64
        )

    def _get_mm(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.memmap_path, dtype=np.uint8, mode="r", shape=self.shape)
        return self._mm

    def __len__(self) -> int:
        return len(self.bank_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int, int]:
        mm = self._get_mm()
        arr_u8 = np.array(mm[self.bank_indices[index]], copy=True)
        x = torch.from_numpy(arr_u8).permute(2, 0, 1).to(dtype=torch.float32) / 255.0

        if self.train:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
            if self.contrast_jitter > 0.0:
                alpha = random.uniform(1.0 - self.contrast_jitter, 1.0 + self.contrast_jitter)
                mu = x.mean()
                x = ((x - mu) * alpha + mu).clamp(0.0, 1.0)
            if self.brightness_jitter > 0.0:
                delta = random.uniform(-self.brightness_jitter, self.brightness_jitter)
                x = (x + delta).clamp(0.0, 1.0)
            x = degrade_stage(x, blur_p=self.blur_p, sharpen_p=self.sharpen_p)
            if self.bandlimit_p > 0.0:
                x = apply_bandlimit_batch(
                    x.unsqueeze(0),
                    p=self.bandlimit_p,
                    r_min=self.bandlimit_r_range[0],
                    r_max=self.bandlimit_r_range[1],
                ).squeeze(0)

        return (
            x.contiguous(),
            int(self.labels[index]),
            int(self.domain_ids[index]),
            int(self.generator_ids[index]),
        )


def domain_balanced_sampler(meta_df: pd.DataFrame) -> WeightedRandomSampler:
    """Create WeightedRandomSampler giving every `(domain, label)` cell equal expected mass."""
    keys = list(zip(meta_df["domain"].astype(str), meta_df["label"].astype(int)))
    counts: dict[tuple[str, int], int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    weights = torch.tensor([1.0 / float(counts[k]) for k in keys], dtype=torch.float64)
    return WeightedRandomSampler(weights=weights, num_samples=len(meta_df), replacement=True)


def build_bank_dataloader(
    cfg: Config,
    split: str,
    batch_size: int,
    train: bool = False,
    balanced: bool = False,
    bandlimit_in_dataset: bool = False,
) -> tuple[DataLoader[tuple[torch.Tensor, int, int, int]], BankDataset]:
    """Construct a DataLoader over `cfg.data.bank_dir` using `domain_balanced_sampler` when `balanced=True`."""
    aug = getattr(cfg, "aug", None)
    blur_p = float(aug.blur_p) if aug is not None else 0.3
    sharpen_p = float(aug.sharpen_p) if aug is not None else 0.3
    br_jit = float(getattr(aug, "brightness_jitter", 0.12)) if aug is not None else 0.12
    co_jit = float(getattr(aug, "contrast_jitter", 0.10)) if aug is not None else 0.10
    bl_p = float(aug.bandlimit_p) if (bandlimit_in_dataset and aug is not None) else 0.0
    bl_rng = tuple(aug.bandlimit_r_range) if aug is not None else (16.0, 32.0)

    ds = BankDataset(
        bank_dir=cfg.data.bank_dir,
        split=split,
        train=train,
        blur_p=blur_p,
        sharpen_p=sharpen_p,
        brightness_jitter=br_jit,
        contrast_jitter=co_jit,
        bandlimit_p=bl_p,
        bandlimit_r_range=bl_rng,  # type: ignore[arg-type]
    )
    sampler = domain_balanced_sampler(ds.meta_df) if balanced else None
    num_workers = int(cfg.data.num_workers)
    use_persistent = bool(cfg.data.persistent_workers) and num_workers > 0
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(train and sampler is None),
        num_workers=num_workers,
        pin_memory=bool(cfg.data.pin_memory) and torch.cuda.is_available(),
        persistent_workers=use_persistent,
    )
    return loader, ds


class ImageDirDataset(Dataset[tuple[torch.Tensor, int, str, str]]):
    """Dataset reading real-world folder trees (labels inferred strictly from folder names).

    Folder rules:
        - `mine_real`, `youtube_real`, `youtube`, `real` -> label 0
        - `ai_other`, `fake`                              -> label 1
    """

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    REAL_FOLDERS = {"mine_real", "youtube_real", "youtube", "real"}
    FAKE_FOLDERS = {"ai_other", "fake"}

    def __init__(
        self,
        root_dir: str | Path,
        size: int = 64,
        crop_mode: str = "native",
        include_groups: tuple[str, ...] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.size = int(size)
        self.crop_mode = crop_mode
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Realworld directory not found: {self.root_dir}")

        self.samples: list[tuple[Path, int, str, str]] = []
        for sub in sorted(d for d in self.root_dir.iterdir() if d.is_dir()):
            name = sub.name
            if include_groups is not None and name not in include_groups:
                continue
            if name in self.REAL_FOLDERS:
                lbl = 0
            elif name in self.FAKE_FOLDERS:
                lbl = 1
            else:
                continue
            for p in sorted(
                fp for fp in sub.rglob("*") if fp.is_file() and fp.suffix.lower() in self.IMAGE_EXTS
            ):
                rel = p.relative_to(sub)
                gen = rel.parts[0] if (lbl == 1 and len(rel.parts) > 1) else ("real" if lbl == 0 else name)
                self.samples.append((p, lbl, name, gen))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str, str]:
        p, lbl, grp, gen = self.samples[index]
        with Image.open(p) as im:
            x = to_64(
                im,
                rng=random.Random(index),
                size=self.size,
                crop_mode=self.crop_mode,
                train=False,
                apply_reencode=False,
                apply_degrade=False,
            )
        return x, lbl, grp, gen
