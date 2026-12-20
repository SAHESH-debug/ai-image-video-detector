"""Retrain both v1 heads after content filtering. The original real-only encoder stays frozen."""
import argparse, csv, hashlib, json, sys, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from spai_mini.config import load_config, seed_everything
from spai_mini.heads import build_spai_detector, extract_spectral_features
from spai_mini.optim import ManualAdamW, bce_with_logits_manual, CosineScheduler
from spai_mini.utils import resolve_device, load_checkpoint, save_checkpoint, setup_amp
from spai_mini.metrics import roc_auc_score_manual
from spai_mini.decisions import calibrate, report
from spai_mini.preprocess import apply_pil_jpeg
from spai_mini.fft_utils import gaussian_blur_dft


def split(root, out):
    seen = set()
    parts = {}
    for name in ("test", "val", "train"):
        with (root / f"data/csv/{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        def digest(row):
            return hashlib.sha256((root / row["path"]).read_bytes()).hexdigest()
        kept = []
        with ThreadPoolExecutor(5) as pool:
            for i in range(0,len(rows),2000):
                sub = rows[i:i+2000]
                for row, h in zip(sub, pool.map(digest, sub)):
                    if name != "test" and h in seen:
                        continue
                    seen.add(h)
                    kept.append(dict(row, sha256=h))
        parts[name] = kept
        print(name, len(rows), "->", len(kept))
    with (root / "data/csv/mfm_train.csv").open() as f:
        old = {r["path"] for r in csv.DictReader(f)}
    if {r["path"] for r in parts["train"] if r["label"]=="0"} != old:
        raise ValueError("Real training set changed. Pretrain a new encoder first.")
    parts["mfm_train"] = [r for r in parts["train"] if r["label"]=="0"]
    for name,rows in parts.items():
        with (out / (name+".csv")).open("w",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return parts


def read_pair(args):
    p, i, aug = args
    with Image.open(p) as im:
        x = im.convert("RGB")
        rgb = np.array(x)
        if not aug:
            return rgb
        rng = random.Random(i + 42)
        if rng.random()<.5:
            x = apply_pil_jpeg(x, rng.randint(60,100))
        return np.stack([rgb, np.asarray(x.transpose(Image.Transpose.FLIP_LEFT_RIGHT))])


@torch.no_grad()
def features(rows, root, model, device, amp, train=False):
    all_x = []
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(rows),384):
            batch = rows[start:start+384]
            arr = np.stack(list(pool.map(read_pair, ((root/r["path"],start+i,train) for i,r in enumerate(batch)))))
            x = torch.from_numpy(arr).to(device).reshape(-1,32,32,3).permute(0,3,1,2).float()/255
            if train:
                x[1::10] = gaussian_blur_dft(x[1::10], .65)
            with amp():
                s,f = extract_spectral_features(model.backbone,x,r0=8.,no_grad=True,sim_mode="pooled")
            all_x.append(torch.cat([s,f],1).float().reshape(len(batch),-1,210))
            if start % (384*40)==0:
                print("feature rows",start,len(rows))
    return torch.cat(all_x),torch.tensor([int(r["label"]) for r in rows],device=device).float()


def predict(model,x):
    return model.head(x[:,:18],x[:,18:])


def main(root,out):
    out.mkdir(parents=True,exist_ok=False)
    parts = split(root,out)
    seed_everything(42)
    dev = resolve_device()
    amp,_ = setup_amp(dev)
    cfg = load_config(root/"configs/detector_clean.yaml")
    model = build_spai_detector(cfg,False).to(dev)
    load_checkpoint(root/cfg.train.backbone_checkpoint,model.backbone,map_location=dev)
    model.eval()
    x,y = features(parts["train"],root,model,dev,amp,True)
    v,vy = features(parts["val"],root,model,dev,amp)
    test,ty = features(parts["test"],root,model,dev,amp)
    for robust in (False,True):
        tag = "detector_robust" if robust else "detector_clean"
        seed_everything(42)
        model.head = build_spai_detector(cfg,False).head.to(dev)
        opt = ManualAdamW(model.head.parameters(),lr=.001,weight_decay=.0001)
        sched = CosineScheduler(opt, t_max=15, eta_min=1e-6)
        best = -1.
        for epoch in range(15):
            model.train()
            for ids in torch.randperm(len(y),device=dev).split(512):
                view = torch.randint(2,(len(ids),),device=dev) if robust else 0
                loss = bce_with_logits_manual(predict(model,x[ids,view]),y[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                p = predict(model,v[:,0]).sigmoid().cpu().numpy()
            auc = roc_auc_score_manual(vy[::2].cpu().numpy(),p[::2])
            if auc>best:
                best=auc
                save_checkpoint(out/(tag+".pt"),model,epoch=epoch+1,best_metric=best)
                meta=calibrate(vy[1::2].cpu().numpy(),p[1::2])
            sched.step()
        load_checkpoint(out/(tag+".pt"),model,map_location=dev)
        meta.update(n_crops=1,agg="mean",experiment=tag)
        with torch.no_grad():
            q = predict(model,test[:,0]).sigmoid().cpu().numpy()
        stats=report(ty.cpu().numpy(),q,meta)
        stats["auc"]=roc_auc_score_manual(ty.cpu().numpy(),q)
        (out/(tag+".json")).write_text(json.dumps(meta,indent=2))
        (out/(tag+"_test.json")).write_text(json.dumps(stats,indent=2))
        np.savez(out/(tag+"_scores.npz"),y_true=ty.cpu().numpy(),y_prob=q)
        print(tag,stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--out",type=Path,default=Path("verified/v1"))
    args=parser.parse_args()
    main(args.root,args.out)
