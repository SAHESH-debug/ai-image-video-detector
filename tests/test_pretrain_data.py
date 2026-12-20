"""Guard the pretraining selection and reuse of its saved crops."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from scripts.mfm_pretrain import ensure_filler_memmap
from spai_mini.pretrain_data import select_reals


def test_mfm_sources_match_across_routes(tmp_path):
    def sample(i):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (64, 64), (i, 10, 120)).save(path)
        return str(path)

    train = pd.DataFrame([dict(path=sample(0), label=0, source="main", split="train")])
    raw = pd.DataFrame([dict(path=sample(i), label=0, source="tiny_imagenet", orig_split="train" if i < 4 else "val")
                        for i in range(1, 5)])
    candidates = pd.concat([train, raw], ignore_index=True).assign(split="mfm_train")
    items = select_reals(train, candidates, raw, 2, 42)
    assert len(items) == 3 and raw.iloc[-1].path not in items.path.tolist()
    assert items.equals(select_reals(train, candidates, raw.iloc[::-1], 2, 42))
    for _ in range(2):
        bank, n = ensure_filler_memmap(tmp_path, items, 64, 42, "test")
        assert n == 2
        assert np.array_equal(bank[:, 0, 0, 0], [int(Path(p).stem) for p in items.path[1:]])
    candidates.loc[0, "label"] = 1
    with pytest.raises(ValueError):
        select_reals(train, candidates, raw, 2, 42)


def test_mfm_missing_input_stops_formal_run(tmp_path):
    selected = pd.DataFrame([dict(path=str(tmp_path / "missing.png"), origin="filler", source="tiny_imagenet")])
    with pytest.raises(ValueError, match="Unreadable"):
        ensure_filler_memmap(tmp_path, selected, 64, 42, "bad")
    assert not list(tmp_path.rglob("bank_info.json"))
