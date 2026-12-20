"""Refit a mini-SPAI classifier on training data using the fixed real-only MFM encoder."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_verified import packed, sigmoid
from spai_mini.config import load_config,seed_everything
from spai_mini.decisions import calibrate,report
from spai_mini.heads import build_spai_detector,extract_spectral_features
from spai_mini.inference import aggregate_logits_batch
from spai_mini.metrics import roc_auc_score_manual
from spai_mini.optim import ManualAdamW,bce_with_logits_manual,CosineScheduler
from spai_mini.utils import resolve_device,setup_amp,load_checkpoint,save_checkpoint


def main(root,out,cache):
    out = out/"v2"
    seed_everything(42)
    cfg=load_config(root/"configs/v2_detector.yaml")
    dev=resolve_device()
    amp,_=setup_amp(dev)
    model=build_spai_detector(cfg,False).to(dev)
    load_checkpoint(root/cfg.train.backbone_checkpoint,model.backbone,map_location=dev)
    model.eval()

    @torch.no_grad()
    def extract(x):
        vals=[]
        tick=time.monotonic()
        for i,xx in enumerate(x.split(96)):
            xx=xx.to(dev).permute(0,3,1,2).float()/255.
            with amp():
                s,f=extract_spectral_features(model.backbone,xx,r0=model.r0,sim_mode=model.sim_mode)
            vals.append(torch.cat([s,f],dim=1))
            if i%80==0:
                print("Features",i*96,"/",len(x),round(time.monotonic()-tick,1),"sec",flush=True)
        return torch.cat(vals)

    @torch.no_grad()
    def probs(z):
        model.eval()
        q=model.head(z[:,:36],z[:,36:])
        return sigmoid(aggregate_logits_batch(q.view(-1,16)).cpu().numpy())

    train=pd.read_csv(out/"train.csv")
    bank=root/"data/crop_bank"
    md=pd.read_csv(bank/"meta.csv")
    md=md[md.split=="train"]
    if set(md.path)!=set(train.path) or not (md.groupby("path").label.first().loc[train.path].values==train.label.values).all():
        raise ValueError("Training bank does not match the audited training manifest")
    info=json.loads((bank/"bank_info.json").read_text())
    x=np.memmap(bank/info["memmap_file"],mode="r",shape=tuple(info["shape"]),dtype=np.uint8)
    tr=extract(torch.from_numpy(x[md.bank_index.values]))
    ty=torch.tensor(md.label.values,dtype=torch.float,device=dev)
    sel,imgs=packed(out,cache,"selection")
    vx=extract(imgs.flatten(0,1))
    opt=ManualAdamW(model.head.parameters(),lr=.001,weight_decay=.0001)
    schedule=CosineScheduler(opt,t_max=24,eta_min=1e-6)
    best=-1
    history=[]
    dest=out/"spai.pt"
    if dest.exists():
        raise FileExistsError(dest)
    for epoch in range(24):
        lr=opt.param_groups[0]["lr"]
        model.train()
        for idx in torch.randperm(len(ty),device=dev).split(256):
            z=tr[idx]
            opt.zero_grad()
            loss=bce_with_logits_manual(model.head(z[:,:36],z[:,36:]),ty[idx])
            loss.backward()
            opt.step()
        p=probs(vx)
        auc=np.mean([roc_auc_score_manual(sel.label.values[m],p[m]) for m in [sel.domain==d for d in ("faces","scenes")]])
        history.append(dict(epoch=epoch+1,lr=lr,mean_domain_auc=auc))
        if auc>best:
            best=float(auc)
            save_checkpoint(dest,model,epoch=epoch+1,best_metric=best)
        schedule.step()
    pd.DataFrame(history).to_csv(out/"spai_history.csv",index=False)
    load_checkpoint(dest,model,map_location=dev)
    model.eval()
    print("Selection AUC",best,flush=True)
    for key in ("calibration","test","fresh"):
        df,inputs=packed(out,cache,key)
        p=probs(extract(inputs.flatten(0,1)))
        if key=="calibration":
            meta=calibrate(df.label.values,p)
            meta.update(experiment="spai",n_crops=16,agg="trimmed_mean")
            (out/"spai.json").write_text(json.dumps(meta,indent=2))
        else:
            summary=report(df.label.values,p,meta)
            summary["auc"]=roc_auc_score_manual(df.label.values,p)
            (out/("spai_"+key+".json")).write_text(json.dumps(summary,indent=2))
            print(key,summary)
        np.savez(out/("spai_"+key+".npz"),y_prob=p,y_true=df.label.values,ids=df.sha256.to_numpy(str))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--out",type=Path,default=Path("verified"))
    parser.add_argument("--cache",type=Path,default=Path("verified/cache"))
    args=parser.parse_args()
    main(args.root,args.out,args.cache)
