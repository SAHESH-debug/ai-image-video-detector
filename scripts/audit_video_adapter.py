"""Evaluate frozen weights without fitting on the final 40-video audit."""
from pathlib import Path
import sys
import argparse
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_video_adapter import load_videos,check_groups,previous,evaluate


def main(folder,model_dir):
    main=load_videos(folder,model_dir/"youtube.json")
    extra=load_videos(folder/"audit",None,audit=True)
    check_groups(main+extra)
    spec,base=previous()
    with np.load(model_dir/"adapter.npz",allow_pickle=False) as f:
        model=dict(f)
    rule=json.loads((model_dir/"rule.json").read_text())
    records=[]
    for split in ["test","demo_test","audit"]:
        rows=[r for r in main+extra if r["split"]==split]
        for record in evaluate(rows,model,rule,spec,base):
            records.append(dict(split=split,**record))
            if record["view"]=="upload" or (record["unit"]=="clip" and record["view"]=="native"):
                print(split,*record.values())
    with (model_dir/"results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (model_dir/"audit.jsonl").write_text("".join(json.dumps({k:r[k] for k in
        ("id","source_id","sha256","label","model","split")}|{"timestamps":r["t"].tolist()})+"\n" for r in extra))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,required=True)
    args=p.parse_args()
    main(args.folder,args.model_dir)
