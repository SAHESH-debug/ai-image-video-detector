"""One explicit list of training images for the two v2 pretraining routes."""
from pathlib import Path
import hashlib
import pandas as pd


def select_reals(train, candidates, raw, limit, seed, include_fillers=True):
    real = train[train.label == 0].copy()
    if real.empty or not real.split.eq("train").all() or real.path.duplicated().any():
        raise ValueError("Expected unique real images from the training split")
    if not candidates.label.eq(0).all() or not candidates.split.eq("mfm_train").all():
        raise ValueError("Invalid pretraining pool")
    if not set(real.path).issubset(candidates.path):
        raise ValueError("A supervised training image is absent from the pretraining pool")
    selected = real[["path", "label", "source"]].assign(origin="train")
    if include_fillers:
        extras = raw[raw.source.isin({"tiny_imagenet", "imagenet64", "eren_celeba_real"})
                     & raw.label.eq(0) & raw.orig_split.eq("train")
                     & raw.path.isin(candidates.path) & ~raw.path.isin(real.path)]
        extras = extras.drop_duplicates("path").sort_values("path")
        if limit > 0 and len(extras) > limit:
            extras = extras.sample(n=limit, random_state=seed)
        selected = pd.concat([selected, extras[["path", "label", "source"]].assign(origin="filler")],
                             ignore_index=True)
    return selected.assign(split="train", seed=seed)


def pretraining_list(root: Path, cfg):
    prefix = cfg.data.csv_prefix
    csv_dir = root / cfg.data.csv_dir
    verified = root / "verified/v2"
    audited = verified.is_dir() and csv_dir.resolve() == (root / "data/csv").resolve()
    train_file = verified / "train.csv" if audited else csv_dir / (prefix + "train.csv")
    train = pd.read_csv(train_file)
    candidates = pd.read_csv(csv_dir / (prefix + "mfm_train.csv"))
    raw = pd.concat([pd.read_csv(p, usecols=["path", "label", "source", "orig_split"])
                     for p in sorted((root / "data/raw_v2/_manifests").glob("*.csv"))], ignore_index=True)
    selected = select_reals(train, candidates, raw, cfg.data.mfm_filler_max,
                            cfg.project.seed, bool(cfg.data.mfm_filler_bank_dir))
    if audited:
        hashes = pd.read_csv(verified.parent / "hashes.csv").set_index("path").sha256
        selected["sha256"] = hashes.loc[selected.path].to_numpy()
        for split in ("selection", "calibration", "test", "fresh", "unseen"):
            held = pd.read_csv(verified / (split + ".csv"), usecols=["sha256"])
            if selected.sha256.isin(held.sha256).any():
                raise ValueError("Pretraining overlap with " + split)
    else:
        for split in ("val", "test", "unseen_eval"):
            held = pd.read_csv(csv_dir / (prefix + split + ".csv"), usecols=["path"])
            if selected.path.isin(held.path).any():
                raise ValueError("Pretraining overlap with " + split)
    data = selected.to_csv(index=False, lineterminator="\n").encode()
    key = hashlib.sha256(data).hexdigest()
    folder = root / cfg.project.runs_dir / cfg.project.experiment_name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("mfm_images_" + key[:16] + ".csv")
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Recorded pretraining list changed")
    if not path.exists():
        path.write_bytes(data)
    return selected, path, key
