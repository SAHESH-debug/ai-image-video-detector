"""Compare both versions on the same untouched images. No threshold fitting here."""
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fit_media import read, predict as linear_predict
from scripts.tune_sources import CONFIG, VIEWS, check_disjoint, load_matched
from spai_mini.metrics import roc_auc_score_manual
from spai_mini.source_heads import predict


def measure(y, x, view, mode, folder, current):
    params = read(folder,mode)
    spec = json.loads((folder/"settings.json").read_text(encoding="utf-8"))[mode]
    scores = (predict if current else linear_predict)(x,params)
    positive = scores >= spec["threshold"]
    real, ai = y==0, y==1
    weak = ((np.abs(scores-spec["threshold"]) <= spec["weak"]) |
            (np.abs(scores-spec["reference_threshold"]) <= spec["weak"]) |
            (positive != (scores>=spec["reference_threshold"])))
    return dict(model="new" if current else "previous",mode=mode,view=view,
                real=int(real.sum()),generated=int(ai.sum()),
                false_alarms=int(positive[real].sum()),missed_ai=int((~positive[ai]).sum()),
                correct_pct=round(float((positive==ai).mean())*100,2),
                auc=round(roc_auc_score_manual(y,scores),5),
                low_margin=int(weak.sum()),
                confident_false_alarms=int((real & positive & ~weak).sum()))


def evaluate(cache, new, old):
    fresh = load_matched(cache,"fresh")
    held = read(cache,"test_stream")
    external = read(cache,"external_stream")
    check_disjoint(*(read(cache,k) for k in ("train","selection","calibration")),fresh,held,external)
    rows = []
    def compare(data, col, name, mode):
        for folder,current in ((old,False),(new,True)):
            row = measure(data["y"],data["x"][:,col],name,mode,folder,current)
            print(*row.values())
            rows.append(row)
    for mode, (columns,_,_) in CONFIG.items():
        for i in columns:
            compare(fresh,i,VIEWS[i],mode)
    compare(held,0,"vp9","video")
    compare(held,1,"held_original","photo")
    for source in sorted(set(external["sources"])):
        part = {k:v[external["sources"]==source] for k,v in external.items()}
        compare(part,0,source+"_vp9","video")
        compare(part,1,source+"_original","photo")
    with (new/"evaluation.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--previous",type=Path,default=Path("verified/media"))
    args = p.parse_args()
    evaluate(args.cache,args.out,args.previous)
