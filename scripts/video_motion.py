"""Cache pixel measurements at the same timestamps used by the local app."""
import argparse
from pathlib import Path
import sys
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from spai_mini.sequence import temporal_features


def extract(job):
    folder,key=job
    clip=folder/"clips"/(key+".mp4")
    cache=folder/"motion"/(key+".npz")
    with np.load(folder/"features"/(key+".npz"),allow_pickle=False) as f:
        times=f["times"]
        digest=f["digest"].item()
    if hashlib.sha256(clip.read_bytes()).hexdigest()!=digest:
        raise ValueError("Changed clip "+key)
    if cache.is_file():
        with np.load(cache,allow_pickle=False) as prev:
            if prev["digest"].item()!=digest:
                raise ValueError("Stale motion data")
        return
    output=temporal_features(clip,times)
    if output is None:
        raise ValueError("Insufficient motion data "+key)
    np.savez(cache,motion=output,digest=digest)


def main(folder,manifest):
    rows=[json.loads(s) for s in manifest.read_text().splitlines()]
    (folder/"motion").mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(extract,[(folder,r["id"]) for r in rows])):
            if i%25==0:print(i,len(rows),flush=True)
    print("Ready",len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    args=parser.parse_args()
    main(args.folder,args.manifest)
