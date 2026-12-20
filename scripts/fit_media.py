"""Fit two small discriminants on frozen descriptors. Never load test labels for fitting."""
import argparse
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from spai_mini.decisions import strict_cutoff
from spai_mini.metrics import roc_auc_score_manual


def read(cache, name):
    with np.load(cache/(name+".npz"), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def combine(*parts):
    return {k:np.concatenate([p[k] for p in parts]) for k in ("x","y","ids")}


def fit(x, y, importance, penalty):
    # One target per original, split the weight among its five matched views.
    w = np.asarray(importance, dtype=float)
    w = np.tile(w/w.sum(), len(x))
    labels = np.repeat(y * 2.0 - 1., x.shape[1])
    x = x.reshape(len(w),-1).astype(np.float64)
    center = np.average(x, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((x-center)**2, axis=0, weights=w)),.001)
    z = np.clip((x-center)/scale,-5.,5.)
    zw = z.T*w
    a = zw @ z
    a.flat[::len(a)+1] += penalty * len(y)
    beta = np.linalg.solve(a, zw @ labels)
    return dict(center=center, scale=scale, beta=beta)


def predict(x, params):
    normalized = (x - params["center"]) / params["scale"]
    return np.clip(normalized,-5.,5.) @ params["beta"]


def cutoffs(y, pred, importance, cap, video=False):
    # Keep a cap on empirical false alarms. Compare views of the same image as a group.
    weights = np.array(importance, float)
    weights /= weights.sum()
    real, ai = pred[y==0], pred[y==1]
    grid = np.unique(np.quantile(pred,np.linspace(.01,.99,350)))
    fpr = np.stack([np.mean(real >= t,axis=0) for t in grid])
    recall = np.stack([np.mean(ai >= t,axis=0) for t in grid])
    allowed = (fpr @ weights <= cap) & (fpr[:,0] <= .09)
    benefit = (recall - fpr) @ weights
    chosen = np.argmax(np.where(allowed, benefit, -np.inf))
    if not allowed.any():
        raise ValueError("No eligible threshold")
    t = grid[chosen]
    balanced = float(t)
    if video:
        # Protect real uploads separately for AVC frames and recompressed screenshots.
        t = max(t, strict_cutoff(real[:,3],.10), strict_cutoff(real[:,4],.10))
    diff = np.abs(pred-t)
    margins = np.quantile(diff, [.20,.60], axis=0) @ weights
    return dict(threshold=float(t), weak=float(margins[0]), strong=float(margins[1]),
                reference_threshold=balanced, calibration_fpr=(real>=t).mean(axis=0).tolist(),
                calibration_recall=(ai>=t).mean(axis=0).tolist())


def fit_models(cache, folder, original):
    train, select, cal = (read(cache,k) for k in ("train","selection","calibration"))
    data = combine(train,select)
    if len(np.unique(data["ids"])) != len(data["ids"]) or set(data["ids"]) & set(cal["ids"]):
        raise ValueError("Overlapping images")
    folder.mkdir(exist_ok=True, parents=True)
    info = dict(modes=cal["modes"].tolist(), n_fit=len(data["y"]), n_cal=len(cal["y"]),
                policy_sha256=hashlib.sha256((original/"policy.json").read_bytes()).hexdigest())
    for name, importance, cap in (("photo",[6,2,2,1,1],.13), ("video",[1,1,2,5,5],.15)):
        # Choose regularization by mean image-level AUC within each view.
        candidates = []
        for penalty in (.005,.05,.5,5.):
            params = fit(train["x"],train["y"],importance,penalty)
            scores = predict(select["x"],params)
            auc = [roc_auc_score_manual(select["y"],p) for p in scores.T]
            candidates.append((float(np.average(auc,weights=importance)),penalty))
        print(name, "selection",candidates,flush=True)
        best, penalty = max(candidates)
        params = fit(data["x"],data["y"],importance,penalty)
        pred = predict(cal["x"],params)
        rule = cutoffs(cal["y"],pred,importance,cap,video=name=="video")
        path = folder/(name+".npz")
        np.savez(path,**params)
        info[name] = dict(**rule, selection_auc=best, penalty=penalty,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(name,rule,flush=True)
    (folder/"settings.json").write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--original",type=Path,default=Path("verified/v2"))
    args=p.parse_args()
    fit_models(args.cache,args.out,args.original)
