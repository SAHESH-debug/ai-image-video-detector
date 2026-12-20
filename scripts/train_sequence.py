"""Fit on training clips, constrain false alarms on calibration, evaluate other clips."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from spai_mini.sequence import pooled_features, kernel, sequence_scores
from spai_mini.media_review import decision_values,video_adapter
from scripts.train_video_adapter import check_groups


def read_data(folder,manifest,split=None):
    rows=[]
    for line in manifest.read_text(encoding="utf-8").splitlines():
        r=json.loads(line)
        if split:
            r["split"]=split
        key=r["id"]
        if r.get("error"):
            raise ValueError("Missing clip "+key)
        with np.load(folder/"features"/(key+".npz"),allow_pickle=False) as f, np.load(
                folder/"motion"/(key+".npz"),allow_pickle=False) as m:
            if f["digest"].item()!=m["digest"].item() or f["digest"].item()!=r["sha256"]:
                raise ValueError("Changed clip "+key)
            x=f["x"][:,0]
            old=decision_values(x,"video")
            rows.append(dict(r,visual=pooled_features(x),motion=m["motion"],count=len(x),
                             old=float(np.median(old)),thumb=f["thumb"]))
    return rows


def arrays(rows):
    return [np.stack([r[k] for r in rows]) for k in ("visual","motion","old","count")]


def fit(rows,calibration):
    strengths=[.2,.01,.2,.2]
    model=dict(gamma=np.array([0.,.1,.1,.5]), mix=np.array([.56,.24,.20]),
               strong=np.array(video_adapter()[0]["strong"]),threshold=np.array(0.))
    target=np.array([r["label"] for r in rows])*2.-1.
    if target.sum()!=0 or len(set(target))!=2:
        raise ValueError("Expected balanced real and AI training clips")
    for name in ("visual","motion"):
        x=np.stack([r[name] for r in rows])
        mu=x.mean(0)
        sd=np.maximum(.0001,x.std(0))
        z=np.clip((x-mu)/sd,-4.,4.)
        weights=[]
        for g,penalty in zip(model["gamma"],strengths):
            gram=kernel(z,z,g)+penalty*np.eye(len(z))
            weights.append(np.linalg.solve(gram,target))
        for k,v in (("bank",z),("center",mu),("scale",sd),("weights",np.stack(weights))):
            model[name+"_"+k]=v
    scores,protected=sequence_scores(*arrays(calibration),model)
    real=np.array([r["label"]==0 for r in calibration])
    # Zero is the natural decision boundary. Only raise it to protect real clips.
    model["threshold"]=np.array(max(0.,scores[real & ~protected].max()+1e-4))
    scores,_=sequence_scores(*arrays(calibration),model)
    if np.mean(scores[real]>=0)>.10:
        raise ValueError("Real clip target missed on calibration")
    model["weak"]=np.array(float(np.quantile(np.abs(scores),.25)))
    return model


def save(model,folder):
    folder.mkdir(parents=True,exist_ok=True)
    weights=folder/"classifier.npz"
    np.savez_compressed(weights,**model)
    digests={f:hashlib.sha256((ROOT/"verified"/f).read_bytes()).hexdigest()
             for f in ("sources/settings.json","youtube/rule.json","v2/policy.json")}
    digests["sequence/classifier.npz"]=hashlib.sha256(weights.read_bytes()).hexdigest()
    info=dict(fingerprints=digests,weights=model["mix"].tolist(),
              threshold=float(model["threshold"]),weak=float(model["weak"]),
              strong_prior=float(model["strong"]))
    (folder/"policy.json").write_text(json.dumps(info,indent=2))


def evaluate(rows,model,name,decisions):
    x=arrays(rows)
    y=np.array([r["label"] for r in rows])
    score,protected=sequence_scores(*x,model)
    for row,old,new,retained in zip(rows,x[2],score,protected):
        decisions.append(dict(sample=name,clip_id=row["id"],source=row["model"],
                              label=int(row["label"]),previous=int(old>=0),
                              sequence=int(new>=0),kept_prior=bool(retained)))
    out=[]
    for method,vals in [("previous",x[2]),("sequence",score)]:
        correct=(vals>=0)==y
        row=dict(sample=name,method=method,real=int(sum(y==0)),ai=int(sum(y==1)),
                 correct_real=int(sum(correct[y==0])),correct_ai=int(sum(correct[y==1])),
                 accuracy_percent=round(100*float(correct.mean()),2))
        print(*row.values(),flush=True)
        out.append(row)
    return out


def run(bank,folder,extra=None,compressed=None,locked=False):
    base=ROOT/"verified/youtube"
    data=read_data(bank,base/"split.jsonl")+read_data(bank/"audit",base/"audit.jsonl")
    if extra:
        extra_rows=read_data(extra,extra/"downloads.jsonl","fresh")
        reserved=(ROOT/"verified/sequence/holdout_ids.txt").read_text().splitlines()
        if (len(extra_rows)!=40 or sum(r["label"] for r in extra_rows)!=20 or
                {r["id"] for r in extra_rows}!=set(reserved)):
            raise ValueError("Incomplete independent evaluation")
        data.extend(extra_rows)
    check_groups(data)
    def subset(k):
        return [r for r in data if r["split"]==k]
    if locked:
        policy=json.loads((folder/"policy.json").read_text())
        digest=hashlib.sha256((folder/"classifier.npz").read_bytes()).hexdigest()
        if digest!=policy["fingerprints"]["sequence/classifier.npz"]:
            raise ValueError("Model differs from frozen classifier")
        with np.load(folder/"classifier.npz",allow_pickle=False) as f:
            model=dict(f)
    else:
        if extra:
            raise ValueError("Use --locked to evaluate fresh clips")
        model=fit(subset("train"),subset("calibration"))
        save(model,folder)
    records=[]
    decisions=[]
    for group in ("calibration","test","demo_test","audit","fresh"):
        sample=subset(group)
        if sample:
            records.extend(evaluate(sample,model,group,decisions))
    if compressed:
        matched=read_data(compressed,compressed/"downloads.jsonl","compressed")
        if {r["id"] for r in matched}!={r["id"] for r in subset("audit")}:
            raise ValueError("Mismatched compression check")
        records.extend(evaluate(matched,model,"compressed",decisions))
    with (folder/"decisions.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    with (folder/"evaluation.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if extra:
        (folder/"fresh.jsonl").write_text("".join(json.dumps({k:r[k] for k in
            ("id","label","model","source_id","sha256","count","path")})+"\n" for r in subset("fresh")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fresh",type=Path)
    p.add_argument("--compressed",type=Path)
    p.add_argument("--locked",action="store_true")
    args=p.parse_args()
    run(args.bank,args.out,args.fresh,args.compressed,args.locked)
