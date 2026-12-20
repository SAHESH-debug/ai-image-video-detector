"""Train an RGB comparator and a Fourier + RGB CNN. Never read test labels here."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spai_mini.config import seed_everything
from spai_mini.decisions import calibrate
from spai_mini.hybrid import SpectralCNN
from spai_mini.inference import aggregate_logits_batch
from spai_mini.metrics import roc_auc_score_manual
from spai_mini.optim import ManualAdamW, CosineScheduler, bce_with_logits_manual
from spai_mini.utils import setup_amp, resolve_device, save_checkpoint, load_checkpoint


def packed(out,cache,key):
    frame=pd.read_csv(out/(key+".csv"))
    meta=json.loads((cache/(key+".json")).read_text())
    data=np.load(cache/(key+".npy"),mmap_mode="c")
    if (meta["ids"]!=frame.sha256.tolist() or data.shape!=(len(frame),meta["n"],64,64,3)
            or meta["seed"]!=42 or data.dtype!=np.uint8
            or meta["n"]!=(2 if key=="train" else 16)
            or meta["mode"]!=(key[6:] if key.startswith("fresh_") else "clean")
            or len(meta["unique"])!=len(frame) or not all(1<=n<=meta["n"] for n in meta["unique"])):
        raise ValueError("Stale or mismatched image cache: "+key)
    frame["distinct_crops"]=meta["unique"]
    return frame,torch.from_numpy(data)


def train_data(root,out,cache):
    frame,native=packed(out,cache,"train")
    bank=root/"data/crop_bank"
    info=json.loads((bank/"bank_info.json").read_text())
    md=pd.read_csv(bank/"meta.csv")
    md=md[md.split=="train"].copy()
    md["pos"]=md.groupby("path").cumcount()
    ix=md.pivot(index="path",columns="pos",values="bank_index").loc[frame.path].to_numpy()
    if ix.shape!=(len(frame),2) or not np.array_equal(md.groupby("path").label.first().loc[frame.path],frame.label):
        raise ValueError("Rebuild the 2-crop training bank")
    x=np.memmap(bank/info["memmap_file"],mode="r",shape=tuple(info["shape"]),dtype=np.uint8)
    pairs=torch.from_numpy(x[ix])
    images=torch.cat((pairs,native),dim=1)
    return images.flatten(0,1),torch.tensor(frame.label.to_numpy(),dtype=torch.float32).repeat_interleave(images.shape[1])


def augment(x):
    # Same processing choices for both classes. Augment an entire shuffled mini-batch.
    import random
    if random.random()<.5:
        x=x.flip(3)
    contrast=1+0.24*(torch.rand((len(x),1,1,1),device=x.device)-0.5)
    delta=0.16*(torch.rand_like(contrast)-0.5)
    x=((x-.5)*contrast+.5+delta).clamp(0,1)
    draw=random.random()
    if draw<.12:
        from spai_mini.fft_utils import gaussian_blur_dft
        x=gaussian_blur_dft(x,random.uniform(.45,1.2))
    elif draw<.22:
        from torch.nn.functional import interpolate
        small=interpolate(x,size=(32,32),mode="bicubic",align_corners=False,antialias=True)
        x=interpolate(small,size=(64,64),mode="bicubic",align_corners=False).clamp(0,1)
    return x


@torch.no_grad()
def score(model,images,dev,amp,batch=256,unique=None):
    model.eval()
    k=images.shape[1]
    vals=[]
    for x in images.flatten(0,1).split(batch):
        x=x.to(dev).permute(0,3,1,2).float()/255.
        with amp():
            vals.append(model(x).float())
    cropped=torch.cat(vals).reshape(-1,k)
    pooled=aggregate_logits_batch(cropped)
    if unique is not None:
        # Tiny inputs are padded at the end of the fixed-size cache only.
        for n in set(unique)-{k}:
            ix=torch.as_tensor(np.flatnonzero(unique==n),device=dev)
            pooled[ix]=aggregate_logits_batch(cropped[ix,:n])
    return pooled.cpu().numpy()


def train_one(out,kind,x,y,selection,dev,amp,scaler,epochs,seed):
    seed_everything(seed)
    model=SpectralCNN(kind=="spectral").to(dev,memory_format=torch.channels_last)
    opt=ManualAdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    schedule=CosineScheduler(opt,t_max=epochs,eta_min=.00003)
    val,images=selection
    best=-1.
    history=[]
    dest=out/f"{kind}_{seed}.pt"
    for epoch in range(epochs):
        start=time.perf_counter()
        lr=opt.param_groups[0]["lr"]
        model.train()
        for idx in torch.randperm(len(x),device=dev).split(256):
            xx=augment(x[idx].permute(0,3,1,2).float()/255)
            opt.zero_grad()
            with amp():
                logits=model(xx)
                loss=bce_with_logits_manual(logits,y[idx])
            if scaler is None:
                loss.backward()
                opt.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        logits=score(model,images,dev,amp,unique=val.distinct_crops.to_numpy())
        groups=[val.domain==d for d in ["faces","scenes"]]
        auc=[roc_auc_score_manual(val.label.to_numpy()[i],logits[i]) for i in groups]
        criterion=float(np.mean(auc))
        history.append(dict(epoch=epoch+1,lr=lr,face_auc=auc[0],scene_auc=auc[1],selection_auc=criterion))
        print(kind,seed,epoch+1,round(criterion,4),round(time.perf_counter()-start,1),"s",flush=True)
        if criterion>best:
            save_checkpoint(dest,model,epoch=epoch+1,best_metric=criterion,extra={"kind":kind,"seed":seed})
            best=criterion
        schedule.step()
    pd.DataFrame(history).to_csv(dest.with_suffix(".csv"),index=False)
    load_checkpoint(dest,model,map_location=dev)
    return model


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x.astype(np.float64),-50,50)))


def main(args):
    out=args.out/"v2"
    dev=resolve_device()
    amp,scaler=setup_amp(dev)
    x,y=train_data(args.root,out,args.cache)
    x,y=x.to(dev),y.to(dev)
    selection=packed(out,args.cache,"selection")
    calibration=packed(out,args.cache,"calibration")
    print("Training crops",len(y),"selection",len(selection[0]),"calibration",len(calibration[0]),flush=True)
    names=[]
    predictions=[]
    for kind in ("cnn","spectral"):
        for seed in args.seeds:
            dest=out/f"{kind}_{seed}.pt"
            if dest.exists():
                raise FileExistsError("Use a fresh output directory to preserve "+str(dest))
            model=train_one(out,kind,x,y,selection,dev,amp,scaler,args.epochs,seed)
            names.append(dest.name)
            predictions.append([score(model,pair[1],dev,amp,unique=pair[0].distinct_crops.to_numpy()) for pair in [selection,calibration]])
    labels=selection[0].label.to_numpy()
    # Mixing weights and checkpoint selection use only selection images.
    val_scores=np.stack([p[0] for p in predictions])
    cal_scores=np.stack([p[1] for p in predictions])
    grid=[]
    for w in (0.,.25,.5,.75,1.):
        mix=np.repeat([1-w,w],len(args.seeds))/len(args.seeds)
        logit=mix@val_scores
        by_domain=[roc_auc_score_manual(labels[i],logit[i]) for i in
                   [selection[0].domain==d for d in ("faces","scenes")]]
        grid.append(dict(spectral_fraction=w,mean_auc=float(np.mean(by_domain)),domains=by_domain,weights=mix.tolist()))
    choice=max(grid,key=lambda r:r["mean_auc"])
    meta=calibrate(calibration[0].label.to_numpy(),sigmoid(np.array(choice["weights"])@cal_scores))
    meta.update(choice,models=names,grid=grid,n_crops=16,agg="trimmed_mean",seed=42,
                fingerprints={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in names})
    for i,name in enumerate(names):
        single=calibrate(calibration[0].label.to_numpy(),sigmoid(cal_scores[i]))
        (out/name).with_suffix(".json").write_text(json.dumps(single,indent=2))
    (out/"policy.json").write_text(json.dumps(meta,indent=2))
    print("Locked before test",choice,meta["decision_threshold"],meta["uncertainty_margin"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,default=Path("verified"))
    p.add_argument("--cache",type=Path,default=Path("verified/cache"))
    p.add_argument("--seeds",type=int,nargs="+",default=[42,77])
    p.add_argument("--epochs",type=int,default=14)
    main(p.parse_args())
