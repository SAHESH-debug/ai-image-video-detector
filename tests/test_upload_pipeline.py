"""Tiny integration check with synthetic images, real file hashing and local weights."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
from PIL import Image
import torch

import app
from scripts.verified_v1 import split
from spai_mini.config import load_config
from spai_mini.ensemble import ImageEnsemble
from spai_mini.hybrid import SpectralCNN
from spai_mini.inference import predict_image_multicrop
from spai_mini.utils import setup_amp, save_checkpoint


def test_new_upload_after_split(tmp_path, monkeypatch):
    folder = tmp_path / "data/csv"
    folder.mkdir(parents=True)
    for i in range(3):
        arr = np.random.default_rng(i).integers(0, 256, (160, 160, 3), dtype=np.uint8)
        Image.fromarray(arr).save(tmp_path / f"{i}.png")
    for name, rows in {"train": [(0, 0), (1, 1)], "val": [(2, 1)], "test": [(1, 1)],
                       "mfm_train": [(0, 0)]}.items():
        with (folder / (name + ".csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label"])
            w.writerows([(f"{i}.png", label) for i, label in rows])
    sets = split(tmp_path, tmp_path)
    assert len(sets["train"]) == 1
    path = tmp_path / "spectral_tiny.pt"
    save_checkpoint(path, SpectralCNN())
    meta = dict(models=[path.name], weights=[1.0], agg="trimmed_mean",
                fingerprints={path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
                decision_threshold=.5, uncertainty_margin=.05, n_crops=16, source_file="test")
    (tmp_path / "policy.json").write_text(json.dumps(meta))
    dev = torch.device("cpu")
    model = ImageEnsemble(tmp_path, dev)
    cfg = load_config(Path("configs/v2_detector.yaml"))
    cfg.infer.uncertainty_margin = .05
    monkeypatch.setitem(app.MODEL_CACHE, "v2_native64", (model, cfg, meta))
    with Image.open(tmp_path / sets["test"][0]["path"]) as img:
        labels, text, *_ = app.analyze_image(img, variant="v2_native64")
        result = predict_image_multicrop(model, img, cfg, dev, setup_amp(dev)[0])
    assert abs(result["prob"] - labels["Fake (AI-Generated)"]) < 1e-5
    assert "Outcome" in text and len(result["boxes"]) == 16
