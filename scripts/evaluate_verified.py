"""Evaluate the locked image-level model on fresh, historical and edited images."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_verified import packed, sigmoid, score
from spai_mini.ensemble import ImageEnsemble
from spai_mini.decisions import report, outcomes
from spai_mini.metrics import roc_auc_score_manual, bootstrap_ci
from spai_mini.utils import resolve_device, setup_amp


def summarize(frame, prob, policy, name, split):
    y=frame.label.to_numpy()
    r=report(y,prob,policy)
    result=dict(split=split,model=name,n=len(y))
    for key in ["real_row","ai_row"]:
        for tag,value in zip(["real","uncertain","ai"],r[key]):
            result[key.replace("_row","_as_")+tag]=value
    for key in ("balanced","conservative"):
        result.update({key+"_"+k:v for k,v in r[key].items()})
    result.update(uncertain=r["uncertain"],decided_accuracy=r["decided_accuracy"])
    if len(set(y))==2:
        result["auc"]=roc_auc_score_manual(y,prob)
        if name=="combined":
            _,lo,hi=bootstrap_ci(y,prob,roc_auc_score_manual,n_boot=500)
            result.update(auc_lower=lo,auc_upper=hi)
    return result


def main(base, cache, splits):
    out=base/"v2"
    dev=resolve_device()
    amp,_=setup_amp(dev)
    net=ImageEnsemble(out,dev)
    policy=net.policy
    rows=[]
    slices=[]
    for key in splits:
        frame,x=packed(out,cache,key)
        if frame.sha256.duplicated().any():
            raise ValueError("Duplicate inputs")
        if key.startswith("fresh_") and frame.sha256.tolist()!=pd.read_csv(out/"fresh.csv").sha256.tolist():
            raise ValueError("Edited images are not matched")
        before=time.perf_counter()
        matrix=np.stack([score(member,x,dev,amp,unique=frame.distinct_crops.to_numpy()) for member in net.members])
        data=frame[["sha256","label","domain","generator"]].copy()
        for name,logits in zip(net.names,matrix):
            p=sigmoid(logits)
            data[Path(name).stem]=p
            meta=json.loads((out/name).with_suffix(".json").read_text())
            rows.append(summarize(frame,p,meta,name,key))
        prob=sigmoid(np.array(policy["weights"])@matrix)
        data["score"]=prob
        data["outcome"]=outcomes(prob,policy["uncertain_low"],policy["uncertain_high"])
        data.to_csv(out/(key+"_predictions.csv"),index=False)
        row=summarize(frame,prob,policy,"combined",key)
        row["ms_per_image"]=1000*(time.perf_counter()-before)/len(frame)
        rows.append(row)
        print(key,row,flush=True)
        for col in ("domain","generator","source"):
            for tag,sub in frame.groupby(col):
                slices.append(dict(group=col,value=tag,**summarize(sub,prob[sub.index],policy,"combined",key)))
        del x
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(slices).to_csv(out/"breakdown.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("verified"))
    p.add_argument("--cache",type=Path,default=Path("verified/cache"))
    p.add_argument("--splits",nargs="+",default=["test","fresh","fresh_jpeg50","fresh_resize","fresh_blur","unseen"])
    args=p.parse_args()
    main(args.out,args.cache,args.splits)
