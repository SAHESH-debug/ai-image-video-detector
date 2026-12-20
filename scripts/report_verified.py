"""Audit held-out decisions and compare models on identical images after training."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
import json
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import detect_low_evidence
from spai_mini.decisions import strict_cutoff
from spai_mini.metrics import roc_auc_score_manual


def audit(root, out, cache, key):
    inputs = pd.read_csv(out / (key + ".csv"))
    scores = pd.read_csv(out / (key + "_predictions.csv"))
    packed = json.loads((cache / (key + ".json")).read_text())
    if packed["ids"] != scores.sha256.tolist() or not inputs[["sha256", "label"]].equals(scores[["sha256", "label"]]):
        raise ValueError("Mismatched evaluation images")

    def flat(path):
        with Image.open(root / path) as img:
            return any("flat /" in w for w in detect_low_evidence(img.convert("RGB")))

    with ThreadPoolExecutor(4) as pool:
        flags = list(pool.map(flat, inputs.path))
    blocked = np.array(flags) | (np.array(packed["unique"]) < 4)
    scores.loc[blocked, "outcome"] = "insufficient_detail"
    counts = []
    for label, rows in scores.groupby("label"):
        totals = rows.outcome.value_counts()
        counts.append(dict(split=key, label=label, n=len(rows),
                           **{k: int(totals.get(k, 0)) for k in ["real", "uncertain", "fake", "insufficient_detail"]}))

    # Descriptive ROC comparison only. These thresholds are never used for inference.
    with np.load(out / ("spai_" + key + ".npz")) as a:
        if a["ids"].tolist() != packed["ids"] or not np.array_equal(a["y_true"], scores.label):
            raise ValueError("Mismatched SPAI scores")
        scores["spai"] = a["y_prob"]
    comparisons = []
    for model in ("cnn_42", "cnn_77", "spectral_42", "spectral_77", "spai", "score"):
        neg = scores.loc[scores.label == 0, model].to_numpy()
        pos = scores.loc[scores.label == 1, model].to_numpy()
        t = strict_cutoff(neg)
        comparisons.append(dict(split=key, model=model if model != "score" else "combined",
                                n_real=len(neg), n_ai=len(pos), false_alarms=int((neg >= t).sum()),
                                recall=float((pos >= t).mean()), auc=roc_auc_score_manual(scores.label.to_numpy(), scores[model].to_numpy())))
    return counts, comparisons


def matched_history(root, out):
    base = root / "results/predictions"
    names = ["official_spai_zeroshot_v2_test_n200", "v2_detector_ft_v2_test", "v2_baseline_cnn_v2_test"]
    matched = None
    for name in names:
        frame = pd.read_csv(base / (name + ".csv"))
        with np.load(base / (name + ".npz")) as a:
            if not np.array_equal(a["y_true"], frame.label) or not np.allclose(frame.prob, a["y_prob"], atol=0.0001):
                raise ValueError("Historical CSV and predictions disagree")
            frame[name] = a["y_prob"]
        def relative(p):
            # Older official SPAI exports used absolute Windows paths.
            path = Path(p)
            if "data" not in path.parts:
                raise ValueError(f"Missing dataset root for {p}")
            return Path(*path.parts[path.parts.index("data"):]).as_posix()
        frame["path"] = frame.path.map(relative)
        sub = frame[["path", "label", name]]
        matched = sub if matched is None else matched.merge(sub, on=["path", "label"], validate="one_to_one")
    if len(matched) != 200:
        raise ValueError("Missing historical images")
    pd.DataFrame([dict(model=n, n=len(matched), auc=roc_auc_score_manual(matched.label.to_numpy(), matched[n].to_numpy()))
                  for n in names]).to_csv(out / "history_matched.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("verified"))
    parser.add_argument("--cache", type=Path, default=Path("verified/cache"))
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    folder = args.out / "v2"
    rows, comparisons = [], []
    for split in ("test", "fresh"):
        counts, comp = audit(args.root, folder, args.cache, split)
        rows.extend(counts)
        comparisons.extend(comp)
    pd.DataFrame(rows).to_csv(folder / "app_counts.csv", index=False)
    pd.DataFrame(comparisons).to_csv(folder / "matched_fpr.csv", index=False)
    if args.history:
        matched_history(args.root, folder)
