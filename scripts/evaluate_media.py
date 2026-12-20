"""Held-out comparison with the earlier binary decisions. Do not tune on the results."""
import argparse
from pathlib import Path
import csv
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fit_media import read,predict
from spai_mini.metrics import roc_auc_score_manual


def evaluate(cache,folder,original):
    data = read(cache,"fresh")
    for split in ("selection","train","calibration"):
        if set(data["ids"]) & set(read(cache, split)["ids"]):
            raise ValueError("Evaluation split overlap")
    previous=json.loads((original/"policy.json").read_text())
    rules=json.loads((folder/"settings.json").read_text())
    binary=previous["decision_threshold"]
    old=data["x"][:,:,:4] @ np.array(previous["weights"]) - np.log(binary/(1-binary))
    models={"previous":old}
    for name in ("photo","video"):
        with np.load(folder/(name+".npz")) as params:
            models[name]=predict(data["x"],params)-rules[name]["threshold"]
    rows=[]
    y=data["y"]
    for model,scores in models.items():
        for mode,values in zip(data["modes"],scores.T):
            calls=(values>=0)
            row=dict(model=model,condition=mode,n=len(y),real_count=int(sum(y==0)),ai_count=int(sum(y==1)),
                     accuracy=float(np.mean(calls==y)),false_alarms=int(sum(calls[y==0])),
                     missed_ai=int(sum(~calls[y==1])),auc=roc_auc_score_manual(y,values))
            rows.append(row)
            print(model,mode,round(row["accuracy"],4),row["false_alarms"],row["missed_ai"])
    with (folder/"evaluation.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--original",type=Path,default=Path("verified/v2"))
    a=p.parse_args()
    evaluate(a.cache,a.out,a.original)
