"""Recreate the paired, resolution-matched ComGenVid sample. Downloads media only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import hashlib
import random
import time
import re
from urllib.parse import quote
import requests

BASE = "https://huggingface.co/datasets/OmerXYZ/comgenvid/resolve/main/"


def candidates(metadata, count):
    rng = random.Random(731)
    groups = {}
    for name,height in (("MSVD",480),("MSVD",720),("Sora",480),("VEO3",720)):
        rows = [x for x in metadata if x["source_model"]==name and x["height"]==height
                and x["width"]>=height and 3<=x["duration_seconds"]<=12]
        rng.shuffle(rows)
        seen = set()
        group = []
        for item in rows:
            filename = item["filename"]
            label = int(name!="MSVD")
            prefix = f"videos/{'fake' if label else 'real'}/{name}/"
            if item["file_name"]!=prefix+filename or "/" in filename or not filename.endswith(".mp4"):
                raise ValueError("Invalid catalog entry")
            if name=="MSVD":
                if not re.fullmatch(r"[a-zA-Z0-9_-]{11}_\d+_\d+\.mp4",filename):
                    continue
                key = filename[:11]
            elif name=="Sora":
                key = filename.rsplit("_",1)[0]
            else:
                key = filename
            if key in seen:
                continue
            seen.add(key)
            clip = hashlib.sha256(item["file_name"].encode()).hexdigest()[:18]
            group.append(dict(id=clip,model=name,source_id=name+"/"+key,label=label,
                              height=height,width=item["width"],duration=item["duration_seconds"],
                              path=item["file_name"]))
        print(name,height,len(group),flush=True)
        groups[name,height] = group
    if count > min(map(len,groups.values())):
        raise ValueError("Insufficient independent video IDs for requested sample")
    for i in range(count):
        for h,ai in ((480,"Sora"),(720,"VEO3")):
            for model in ("MSVD",ai):
                yield groups[model,h][i]


def fetch(row,folder):
    dest=folder/"clips"/(row["id"]+".mp4")
    url=BASE+quote(row["path"],safe="/")
    for attempt in range(3):
        try:
            if not dest.is_file():
                with requests.get(url,timeout=(12,40),stream=True) as resp:
                    resp.raise_for_status()
                    if int(resp.headers.get("Content-Length","0"))>24*1024*1024:
                        raise ValueError("File too large")
                    chunks=bytearray()
                    for chunk in resp.iter_content(65536):
                        chunks.extend(chunk)
                        if len(chunks)>24*1024*1024:
                            raise ValueError("File too large")
                    if b"ftyp" not in chunks[:64] or len(chunks)<1024:
                        raise ValueError("Invalid MP4")
                    tmp=dest.with_suffix(".part")
                    tmp.write_bytes(chunks)
                    tmp.replace(dest)
            data=dest.read_bytes()
            return dict(row,sha256=hashlib.sha256(data).hexdigest(),size=len(data))
        except requests.HTTPError as e:
            reason=str(e.response.status_code)
            if reason in ["401","403","404","429"]:
                break
        except ValueError as e:
            reason=str(e)
            break
        except OSError as e:
            reason=type(e).__name__
        time.sleep(2+attempt)
    return dict(row,error=reason)


def main(folder,manifest,workers):
    (folder/"clips").mkdir(exist_ok=True,parents=True)
    catalog=folder/"meta.jsonl"
    if not catalog.exists():
        resp=requests.get(BASE+"metadata.jsonl",timeout=40)
        resp.raise_for_status()
        catalog.write_bytes(resp.content)
    metadata=[json.loads(s) for s in catalog.read_text(encoding="utf-8").splitlines()]
    eligible={r["id"]:r for r in candidates(metadata,108)}
    jobs=[eligible[k] for k in manifest.read_text(encoding="utf-8").splitlines()]
    results=[]
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0,len(jobs),32):
            results.extend(pool.map(lambda row:fetch(row,folder),jobs[start:start+32]))
            (folder/"downloads.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results),encoding="utf-8")
            print(len(results),Counter(x.get("error",x["model"]) for x in results),
                  sum(x.get("size",0) for x in results)//1000000,"MB",flush=True)
            if sum("error" in x for x in results[-32:])>=14:
                break


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--ids",type=Path,default=Path("verified/youtube/ids.txt"))
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    main(args.folder,args.ids,args.workers)
