"""Fit a regularized video classifier without mixing source videos between splits."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from spai_mini.clip_adapter import combined_score, video_signal, screenshot_verdict
from spai_mini.metrics import roc_auc_score_manual
from spai_mini.source_heads import predict


def assign_splits(rows):
    """Split by source ID before learning or examining any predictions."""
    if len(rows)!=192 or len(set(r["source_id"] for r in rows))!=len(rows):
        raise ValueError("Expected 192 distinct source videos")
    for height,total,nfit,ncal in [(480,64,38,10),(720,32,18,6)]:
        for label in [0,1]:
            bucket = [r for r in rows if r["height"]==height and r["label"]==label]
            if len(bucket)!=total:
                raise ValueError("Missing matched clip")
            bucket.sort(key=lambda r:hashlib.sha256(("yt-split-401/"+r["source_id"]).encode()).digest())
            for i,r in enumerate(bucket):
                r["split"]="train" if i<nfit else "calibration" if i<nfit+ncal else "test"
    return rows


def load_videos(folder,catalog,audit=False):
    rows=[json.loads(s) for s in (folder/"downloads.jsonl").read_text().splitlines()]
    if audit:
        if len(rows)!=40 or Counter(r["label"] for r in rows)!={0:20,1:20}:
            raise ValueError("Incomplete final audit")
        for row in rows:
            row["split"]="audit"
    else:
        assign_splits(rows)
    if catalog is not None:
        rows.extend(json.loads(catalog.read_text(encoding="utf-8")))
    clips=[]
    for row in rows:
        key=row["id"]
        suffix=".mp4" if "path" in row else row.get("extension",".webm")
        digest=hashlib.sha256((folder/"clips"/(key+suffix)).read_bytes()).hexdigest()
        if digest!=row.get("sha256",row.get("digest")):
            raise ValueError("Unexpected video content for "+key)
        with np.load(folder/"features"/(key+".npz"),allow_pickle=False) as f:
            if digest!=f["digest"].item() or not np.isfinite(f["x"]).all():
                raise ValueError("Mismatched frame features")
            clips.append(dict(row,sha256=digest,x=f["x"],thumb=f["thumb"],t=f["times"]))
    check_groups(clips)
    return clips


def check_groups(clips):
    for field in ("id","source_id","sha256"):
        vals=[r[field] for r in clips]
        if field=="source_id":
            vals=[v.replace("MSVD/","youtube/",1) for v in vals]
        if len(set(vals))!=len(clips):
            raise ValueError("Duplicate "+field)
    # Require a manual review if the same image occurs in two different splits.
    small=np.concatenate([r["thumb"] for r in clips]).reshape(-1,576).astype(np.float32)
    splits=np.concatenate([np.repeat(r["split"],len(r["thumb"])) for r in clips])
    norms=np.sum(small*small,axis=1)
    mse=(norms[:,None]+norms[None,:]-2*(small@small.T))/small.shape[1]
    if np.any((mse<9) & (splits[:,None]!=splits[None,:])):
        raise ValueError("Review potential matching frames across splits")


def unpack(rows):
    x=np.concatenate([r["x"] for r in rows])
    y=np.concatenate([np.full(len(r["x"]),r["label"]) for r in rows])
    # Each clip has mass 1, independent of how many readable frames survive.
    w=np.concatenate([np.full(len(r["x"]),1/len(r["x"])) for r in rows])
    return x,y,w


def reference_examples(cache):
    """Replay a fixed sample of training views, never calibration or test images."""
    with np.load(cache/"train.npz") as a,np.load(cache/"train_stream.npz") as b:
        if not np.array_equal(a["ids"],b["ids"]):
            raise ValueError("Mismatched reference training views")
        labels=a["y"]
        idx=np.concatenate([np.flatnonzero(labels==y)[:512] for y in (0,1)])
        return np.concatenate([a["x"][idx,3:5],b["x"][idx]],axis=1),labels[idx]


def train(rows,penalty,replay=None):
    x,y,w=unpack(rows)
    if replay is not None:
        rx,ry=replay
        x=np.concatenate([x,rx])
        y=np.concatenate([y,ry])
        # Allocate 75% of training weight to real video files.
        w=np.concatenate([w,np.full(len(rx),w.sum()/(3*len(rx)))])
    weights=(w[:,None]*np.array([.4,.3,.3])).ravel()
    weights/=weights.sum()
    x=x.reshape(-1,x.shape[-1]).astype(float)
    labels=np.repeat(2.*y-1.,3)
    center=weights@x
    scale=np.maximum(np.sqrt(weights@((x-center)**2)),.001)
    z=np.clip((x-center)/scale,-5.,5.)
    zw=z.T*weights
    mat=zw@z
    mat.flat[::len(mat)+1]+=penalty
    return dict(center=center,scale=scale,beta=np.linalg.solve(mat,zw@labels))


def score_table(rows,x,score):
    # One row per clip. All frames share the clip label.
    start=np.cumsum([0]+[len(r["x"]) for r in rows])
    if start[-1]!=len(x):
        raise ValueError("Mismatched clip sizes")
    return np.stack([np.median(score[i:j],axis=0) for i,j in zip(start[:-1],start[1:])])


def choose_penalty(rows,replay):
    # Regularization chosen exclusively on grouped folds within training.
    penalties=(.03,.3,3.,30.)
    fold=np.zeros(len(rows),dtype=int)
    for label in [0,1]:
        idx=[i for i,r in enumerate(rows) if r["label"]==label]
        np.random.default_rng(246+label).shuffle(idx)
        fold[idx]=np.arange(len(idx))%4
    aucs={p:[] for p in penalties}
    for k in range(4):
        fit=[r for i,r in enumerate(rows) if fold[i]!=k]
        val=[r for i,r in enumerate(rows) if fold[i]==k]
        x,y,w=unpack(val)
        for penalty in penalties:
            scores=video_signal(x,train(fit,penalty,replay))
            med=score_table(val,x,scores)
            aucs[penalty].append(float(np.mean([roc_auc_score_manual([r["label"] for r in val],s)
                                                 for s in med.T])))
    result={k:float(np.mean(v)) for k,v in aucs.items()}
    return max(result,key=result.get),result


def previous():
    folder=ROOT/"verified/sources"
    spec=json.loads((folder/"settings.json").read_text())["video"]
    with np.load(folder/"video.npz",allow_pickle=False) as f:
        params=dict(f)
    return spec,params


def rates(y,w,score):
    # Equal weight per clip and per class.
    return np.array([np.average(score[y==label]>=0,axis=0,weights=w[y==label]) for label in (0,1)])


def calibrate(rows,model,old_spec,old_params,cache):
    x,y,w=unpack(rows)
    prev=predict(x,old_params)-old_spec["threshold"]
    # Retain the original simulated screenshot calibration as a guard against
    # learning that all old camera footage is real and all new footage AI.
    with np.load(cache/"calibration.npz") as a,np.load(cache/"calibration_stream.npz") as b:
        if not np.array_equal(a["ids"],b["ids"]):
            raise ValueError("Mismatched reference views")
        sx=np.concatenate([a["x"][:,3:5],b["x"]],axis=1)
        sy=a["y"]
    sim_prev=predict(sx,old_params)-old_spec["threshold"]
    ref_fpr,ref_tpr=rates(sy,np.ones(len(sy)),sim_prev)
    rates_sim=float((ref_tpr-ref_fpr).mean())
    candidates=[]
    for mix in (0.,.2,.35,.5,.65,.8,1.):
        rule=dict(mix=mix,old_scale=old_spec["strong"])
        raw=combined_score(x,prev,model,rule)
        sim=combined_score(sx,sim_prev,model,rule)
        for t in ([0.] if mix==0 else np.arange(-.4,.51,.01)):
            a,b=rates(y,w,raw-t)
            c,d=rates(sy,np.ones(len(sy)),sim-t)
            # Keep the previous model eligible. Prefer video accuracy while
            # constraining errors on simulated frames from other sources.
            if mix and (a.mean()>.15 or c.mean()>.13 or (d-c).mean()<(rates_sim-.04)):
                continue
            merit=float(.75*np.mean(b-a)+.25*np.mean(d-c))
            candidates.append((merit,dict(rule,threshold=float(t),cal_fpr=a.tolist(),
                              cal_recall=b.tolist(),sim_fpr=c.tolist(),sim_recall=d.tolist())))
    _,best=max(candidates,key=lambda v:v[0])
    raw=combined_score(x,prev,model,best)-best["threshold"]
    best["weak"]=float(np.quantile(np.abs(raw),.25))
    best["strong"]=float(np.quantile(np.abs(raw),.65))
    best["reference_threshold"]=best["threshold"]
    return best


def evaluate(rows,model,rule,old_spec,old_params):
    x,y,w=unpack(rows)
    old=predict(x,old_params)-old_spec["threshold"]
    new=combined_score(x,old,model,rule)-rule["threshold"]
    checked,_=screenshot_verdict(old[:,0],new,rule["weak"])
    result=[]
    for name,score in (("previous",old),("adapted",new)):
        med=score_table(rows,x,score)
        for kind,values,labels in [("frame",score,y),("clip",med,np.array([r["label"] for r in rows]))]:
            views=list(zip(("native","matched_h264","screenshot"),values.T))
            if kind=="frame":
                views.append(("upload",checked if name=="adapted" else old[:,0]))
            for view,p in views:
                ai=labels==1
                result.append(dict(model=name,unit=kind,view=view,real=int((~ai).sum()),ai=int(ai.sum()),
                    false_alarms=int((p[~ai]>=0).sum()),missed_ai=int((p[ai]<0).sum()),
                    accuracy=float(np.mean((p>=0)==ai)),auc=float(roc_auc_score_manual(labels,p))))
    return result


def run(folder,catalog,cache,out):
    rows=load_videos(folder,catalog)
    print("Videos",Counter(r["split"] for r in rows),"frames",sum(len(r["x"]) for r in rows),flush=True)
    fit=[r for r in rows if r["split"]=="train"]
    cal=[r for r in rows if r["split"]=="calibration"]
    replay=reference_examples(cache)
    penalty,aucs=choose_penalty(fit,replay)
    print("Group validation",aucs,flush=True)
    model=train(fit,penalty,replay)
    old_spec,old_params=previous()
    rule=calibrate(cal,model,old_spec,old_params,cache)
    print("Calibration",rule,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    path=out/"adapter.npz"
    np.savez(path,**model)
    rule.update(penalty=penalty,group_auc=aucs,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                old_sha256=old_spec["sha256"],n_fit=len(fit),n_cal=len(cal))
    (out/"rule.json").write_text(json.dumps(rule,indent=2))
    (out/"split.jsonl").write_text("".join(json.dumps({k:r[k] for k in
        ("id","source_id","sha256","label","model","split")}|{"timestamps":r["t"].tolist()})+"\n" for r in rows))
    results=[]
    for part in ["test","demo_test"]:
        sample=[r for r in rows if r["split"]==part]
        if sample:
            for record in evaluate(sample,model,rule,old_spec,old_params):
                results.append(dict(split=part,**record))
                print(part,*record.values(),flush=True)
    with (out/"results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--catalog",type=Path)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.folder,args.catalog,args.cache,args.out)
