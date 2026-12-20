"""Fit separate photo and video classifiers from cached, matched descriptors."""
import argparse
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fit_media import read, combine
from spai_mini.decisions import strict_cutoff
from spai_mini.metrics import roc_auc_score_manual
from spai_mini.optim import ManualAdamW, bce_with_logits_manual
from spai_mini.source_heads import predict
from spai_mini.utils import resolve_device

VIEWS = ("original", "jpeg", "resize", "avc", "screen", "widescreen")
# Input views, importance, maximum rate of real examples labeled AI on calibration.
CONFIG = {
    "photo": ([0,1,2], [.50,.25,.25], [.08,.12,.17]),
    "video": ([3,4,5], [.20,.35,.45], [.13,.13,.13]),
}
SEEDS = (751, 197, 833)
CHECKPOINTS = (2, 4, 6, 8, 12, 16, 22, 30)


def load_matched(cache, split):
    base = read(cache,split)
    extra = read(cache,split + "_stream")
    if tuple(base["modes"]) != VIEWS[:5] or any(
        not np.array_equal(base[k],extra[k]) for k in ("ids","y")
    ):
        raise ValueError(f"Incorrect view order or mismatched images in {split}")
    base["x"] = np.concatenate([base["x"], extra["x"]], axis=1)
    return base


def check_disjoint(*parts):
    ids = np.concatenate([p["ids"] for p in parts])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate images within or across splits")
    if any(set(np.unique(p["y"])) != {0,1} for p in parts):
        raise ValueError("Need both classes in every split")


def train(data, columns, weights, checkpoints, seed):
    """Keep all transformations of each source in the same mini-batch."""
    torch.manual_seed(seed)
    device = resolve_device()
    x = torch.as_tensor(data["x"][:, columns], dtype=torch.float32, device=device)
    y = torch.as_tensor(data["y"], dtype=torch.float32, device=device)
    center = x.mean(dim=(0,1))
    scale = x.std(dim=(0,1), unbiased=False).clamp_min(.001)
    x = ((x-center)/scale).clamp(-5.,5.)
    width = 160
    d = x.shape[-1]
    w = torch.randn(d,width,device=device) * (2/d)**.5
    b = torch.zeros(width,device=device)
    v = torch.randn(width,device=device) * (1/width)**.5
    c = torch.zeros((),device=device)
    params = [p.requires_grad_() for p in (w,b,v,c)]
    opt = ManualAdamW(params,lr=.0012,weight_decay=.01)
    for epoch in range(1, max(checkpoints)+1):
        for ids in torch.randperm(len(x),device=device).split(192):
            opt.zero_grad()
            inp = x[ids]
            h = (inp @ w + b).clamp_min(0)
            # Share the dropout mask across views of one image.
            mask = (torch.rand(len(ids),1,width,device=device) >= .25).float()/.75
            pred = (h * mask) @ v + c
            loss = sum(weight * bce_with_logits_manual(p,y[ids])
                       for weight,p in zip(weights,pred.unbind(1)))
            # Encourage a stable decision after compression and rescaling.
            loss = loss + .04 * pred.var(dim=1,unbiased=False).mean()
            loss.backward()
            opt.step()
        if epoch in checkpoints:
            values = (center,scale,w,b,v,c)
            yield epoch, {k:t.detach().cpu().numpy().copy() for k,t in zip(
                ["center","scale","hidden","bias","out","offset"], values)}


def ensemble(nets):
    return {k: (nets[0][k] if k in ("center","scale") else np.stack([p[k] for p in nets]))
            for k in nets[0]}


def select(train_set, selection, columns, weights):
    predictions = {epoch:[] for epoch in CHECKPOINTS}
    for seed in SEEDS:
        for epoch, params in train(train_set,columns,weights,CHECKPOINTS,seed):
            predictions[epoch].append(predict(selection["x"][:,columns], ensemble([params])))
    results = {}
    for epoch, values in predictions.items():
        scores = np.mean(values,axis=0)
        auc = [roc_auc_score_manual(selection["y"],p) for p in scores.T]
        results[epoch] = float(np.average(auc,weights=weights))
    print("Selection AUC",results,flush=True)
    epoch = max(results,key=results.get)
    return epoch,results[epoch]


def calibrate(y, scores, weights, limits):
    """Maximize AI recall subject to average and per-view false alarm budgets."""
    real, ai = scores[y==0], scores[y==1]
    grid = np.unique(np.quantile(scores,np.linspace(0.,1.,501)))
    fpr = np.stack([(real>=t).mean(0) for t in grid])
    recall = np.stack([(ai>=t).mean(0) for t in grid])
    reference = float(grid[np.argmax((recall-fpr) @ weights)])
    # Use all available budget instead of penalizing every view for the hardest one.
    per_view = [strict_cutoff(v,cap) for v,cap in zip(real.T,limits)]
    threshold = max(strict_cutoff(real.ravel(),.10), *per_view) + 1e-5
    weak,strong = np.quantile(np.abs(scores-threshold),[.20,.60],axis=0) @ weights
    return dict(threshold=threshold, reference_threshold=reference,
                weak=float(weak), strong=float(strong),
                calibration_fpr=(real>=threshold).mean(0).tolist(),
                calibration_recall=(ai>=threshold).mean(0).tolist())


def fit_models(cache, output, original):
    fit, selection, calibration = [load_matched(cache,k) for k in ("train","selection","calibration")]
    check_disjoint(fit,selection,calibration)
    joined = combine(fit,selection)
    output.mkdir(parents=True,exist_ok=True)
    info = dict(seeds=SEEDS,n_fit=len(joined["y"]),n_cal=len(calibration["y"]),
                policy_sha256=hashlib.sha256((original/"policy.json").read_bytes()).hexdigest())
    for mode,(columns,weights,limits) in CONFIG.items():
        print(mode,flush=True)
        epoch,auc = select(fit,selection,columns,weights)
        params = ensemble([next(train(joined,columns,weights,[epoch],seed))[1] for seed in SEEDS])
        scores = predict(calibration["x"][:,columns],params)
        rule = calibrate(calibration["y"],scores,weights,limits)
        path = output/(mode+".npz")
        np.savez_compressed(path,**params)
        info[mode] = dict(**rule,views=[VIEWS[i] for i in columns], weights=weights,
                          limits=limits,epochs=epoch,selection_auc=auc,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(mode,epoch,rule,flush=True)
    (output/"settings.json").write_text(json.dumps(info,indent=2),encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--original",type=Path,default=Path("verified/v2"))
    args = p.parse_args()
    fit_models(args.cache,args.out,args.original)
