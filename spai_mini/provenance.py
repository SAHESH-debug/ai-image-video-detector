"""Identify source files, input order and settings for generated artifacts."""
from pathlib import Path
import csv
import hashlib
import json


def fingerprint(paths, options=None):
    h=hashlib.sha256(json.dumps(options or {},sort_keys=True,default=str).encode())
    for path in paths:
        path=Path(path)
        h.update(path.name.encode())
        with path.open("rb") as f:
            while chunk:=f.read(1024*1024):
                h.update(chunk)
    return h.hexdigest()


def input_key(root, rows):
    """A row order, label or byte change invalidates the old scores."""
    dig=hashlib.sha256()
    for r in rows:
        p=Path(root)/r["path"]
        dig.update(json.dumps(r,sort_keys=True).encode())
        dig.update(hashlib.sha256(p.read_bytes()).digest())
    return dig.hexdigest()


def feature_key(root,cfg):
    root=Path(root)
    paths=[root/"spai_mini"/n for n in ("heads.py","vit_tiny.py","layers.py","datasets.py","fft_utils.py")]
    if not cfg.train.random_backbone:
        paths.append(root/cfg.train.backbone_checkpoint)
    for name in ("train","val","test"):
        paths.append(root/cfg.data.csv_dir/(name+".csv"))
    return fingerprint(paths,[cfg.model, cfg.data.image_size, cfg.project.seed, cfg.project.amp_dtype])


def validated_cache(path, key, labels):
    import numpy as np
    if not path.is_file():
        return False
    try:
        with np.load(path,allow_pickle=False) as d:
            return ("cache_key" in d and d["cache_key"].item()==key and
                    np.array_equal(d["y_true"],labels) and d["y_prob"].shape==labels.shape
                    and np.isfinite(d["y_prob"]).all())
    except (ValueError, KeyError, OSError, EOFError):
        return False
