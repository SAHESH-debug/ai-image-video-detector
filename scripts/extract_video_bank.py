"""Sample local clips through the actual upload pipeline. Each file stays in one split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from spai_mini.ensemble import ImageEnsemble
from spai_mini.media_model import describe, regions
from spai_mini.media_review import usable, video_samples
from spai_mini.utils import resolve_device
from spai_mini.video_views import match_compression, screenshot_copy, distinct_samples


def extract(task):
    path,folder=task
    dst=folder/"features"/(path.stem+".npz")
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if dst.exists():
        with np.load(dst,allow_pickle=False) as prev:
            if prev["digest"].item()!=digest:
                raise ValueError("Video changed: "+path.name)
        return None
    shots=list(distinct_samples(video_samples(path),usable))
    if not shots:
        print("No usable frames",path.name,flush=True)
        return None
    frame_dir=folder/"frames"/path.stem
    frame_dir.mkdir(parents=True,exist_ok=True)
    views=[]
    for j,((t,im,gray),avc) in enumerate(zip(shots,match_compression([s[1] for s in shots]))):
        im.save(frame_dir/f"{j:02}.png",compress_level=1)
        screenshot=screenshot_copy(avc)
        views.append([regions(item)[0] for item in (im,avc,screenshot)])
    return dst,digest,np.stack(views),np.array([s[0] for s in shots]),np.stack([s[2] for s in shots])


def main(folder, research_only=False):
    (folder/"features").mkdir(exist_ok=True)
    main_ids={json.loads(s)["id"] for s in (folder/"downloads.jsonl").read_text().splitlines()}
    direct=[] if research_only else json.loads((ROOT/"verified/youtube/youtube.json").read_text())
    ids=main_ids | {r["id"] for r in direct}
    paths=sorted(folder/"clips"/(key+".mp4") for key in ids)
    print("Checking or extracting",len(paths),flush=True)
    if not paths:
        return
    dev=resolve_device()
    model=ImageEnsemble(ROOT/"verified/v2",dev)
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(paths),9):
            for row in pool.map(extract,[(p,folder) for p in paths[start:start+9]]):
                if row is None:
                    continue
                dst,digest,views,times,thumb=row
                flat=torch.from_numpy(views).flatten(0,1)
                feats=np.concatenate([describe(model,b.to(dev)) for b in flat.split(16)])
                np.savez(dst,x=feats.reshape(len(views),3,-1),times=times,
                         thumb=thumb,digest=digest)
            print(min(start+9,len(paths)),"of",len(paths),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--research-only",action="store_true")
    args=parser.parse_args()
    main(args.folder,args.research_only)
