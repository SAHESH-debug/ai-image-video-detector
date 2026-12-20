"""Download and verify the CIFAKE dataset layout under data/raw/cifake."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spai_mini.config import parse_config_args


EXPECTED_SUBDIRS = [
    ("train", "REAL"),
    ("train", "FAKE"),
    ("test", "REAL"),
    ("test", "FAKE"),
]


def count_cifake_images(cifake_dir: Path) -> dict[str, int]:
    """Count images across the expected train/test REAL/FAKE directories."""
    counts: dict[str, int] = {}
    for split, cls in EXPECTED_SUBDIRS:
        folder = cifake_dir / split / cls
        if not folder.exists():
            counts[f"{split}/{cls}"] = 0
        else:
            counts[f"{split}/{cls}"] = sum(
                1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
    return counts


def find_cifake_root(search_root: Path) -> Path | None:
    """Locate the folder containing train/REAL, train/FAKE, test/REAL, test/FAKE."""
    if all((search_root / s / c).is_dir() for s, c in EXPECTED_SUBDIRS):
        return search_root
    for child in search_root.rglob("train"):
        candidate = child.parent
        if all((candidate / s / c).is_dir() for s, c in EXPECTED_SUBDIRS):
            return candidate
    return None


def main() -> None:
    cfg, _ = parse_config_args("Download and verify CIFAKE dataset")
    target_dir = Path(cfg.data.raw_cifake_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    counts = count_cifake_images(target_dir)
    if all(v == (50000 if k.startswith("train/") else 10000) for k,v in counts.items()):
        print(f"CIFAKE already present at {target_dir}: {counts}")
        return

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is not installed. Install requirements or download CIFAKE manually from "
            "https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images "
            f"and extract into {target_dir}"
        ) from exc

    print("Downloading CIFAKE via kagglehub...")
    downloaded_path = Path(kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images"))
    src_root = find_cifake_root(downloaded_path)
    if src_root is None:
        raise FileNotFoundError(
            f"Could not find train/test REAL/FAKE folders inside {downloaded_path}"
        )

    for split, cls in EXPECTED_SUBDIRS:
        src = src_root / split / cls
        dst = target_dir / split / cls
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.mkdir(exist_ok=True)
        for source in src.iterdir():
            if not source.is_file():
                continue
            target = dst/source.name
            if target.exists():
                if source.read_bytes()!=target.read_bytes():
                    raise FileExistsError(f"Existing file differs from source: {target}")
                continue
            staged = target.with_suffix(target.suffix+".partial")
            shutil.copy2(source,staged)
            staged.replace(target)

    final_counts = count_cifake_images(target_dir)
    print(f"CIFAKE ready at {target_dir}: {final_counts}")


if __name__ == "__main__":
    main()
