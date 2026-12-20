"""Create a disjoint v2 manifest and deterministic image-level inputs for evaluation."""
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spai_mini.preprocess import native_crops


def prepare(root, dest):
    hashes = pd.read_csv(dest/"hashes.csv").set_index("path").sha256
    raw = pd.concat([pd.read_csv(f, dtype={"group_id":str}) for f in
                     sorted((root/"data/raw_v2/_manifests").glob("*.csv"))],ignore_index=True)
    raw = raw.drop_duplicates("path").set_index("path")
    raw["sha256"] = hashes.loc[raw.index]
    raw["family"] = np.where(raw.group_id.isna(),raw.sha256,raw.source+":"+raw.group_id.fillna(""))
    cols = ["label","domain","generator","source","orig_split","sha256","family"]
    csv_dir = root/"data/csv"
    def read(name):
        df = pd.read_csv(csv_dir/(name+".csv"))
        sub = raw.loc[df.path,cols].reset_index()
        if not np.array_equal(sub.label,df.label):
            raise ValueError("Label mismatch in "+name)
        return sub
    mfm = read("v2_mfm_train")
    if (mfm.label!=0).any():
        raise ValueError("Non-real pretraining data")
    train = read("v2_train").drop_duplicates("sha256")
    used = pd.concat([read("v2_all"),mfm])
    groups = {"train":train}
    def fresh(df,prior):
        return df[~df.sha256.isin(prior.sha256) & ~df.family.isin(prior.family)].drop_duplicates("sha256")
    protected = pd.concat([mfm,train])
    for key,name in [("test","v2_test"),("val","v2_val"),("unseen","v2_unseen_eval")]:
        current = read(name)
        groups[key] = fresh(current,protected)
        if key=="test" and len(groups[key])!=len(current):
            raise ValueError("Held-out test set overlaps training. Inspect the split before continuing.")
        protected = pd.concat([protected,groups[key]])
    val = groups.pop("val")
    # Assign families together. Split the old validation pool into selection and calibration.
    choose = val.family.map(lambda s:int(hashlib.sha256(("select42"+s).encode()).hexdigest()[:8],16)%2==0)
    groups["selection"] = val[choose]
    groups["calibration"] = val[~choose]
    # Independent of all existing CSVs. Balance face/scene and real/AI counts.
    pool = fresh(raw[(raw.width>=64)&(raw.height>=64)].reset_index(),used)
    parts = []
    for source,gen,n in [("celeba_hq","real",150),("ffhq_256","real",150),
                         ("140k_faces","face_stylegan",150),("eren_cropped_faces","face_tpdne",150),
                         ("imagenet_nature","real",300),("genimage_subset9","scene_adm",150),
                         ("genimage_subset9","scene_sd14",150)]:
        sub=pool[(pool.source==source)&(pool.generator==gen)].drop_duplicates("family")
        parts.append(sub.sample(n=n,random_state=42))
    groups["fresh"] = pd.concat(parts).sample(frac=1,random_state=42)[["path"]+cols]
    out = dest/"v2"
    out.mkdir(exist_ok=False)
    counts = {}
    for key,sub in groups.items():
        counts[key] = sub.groupby(["domain","label"]).size().to_dict()
        print(key,len(sub),counts[key],flush=True)
        sub.assign(split=key).to_csv(out/(key+".csv"),index=False)
    full = pd.concat([v.assign(split=k) for k,v in groups.items()])
    for col in ["sha256","family"]:
        if full.groupby(col).split.nunique().max()!=1:
            raise RuntimeError("Overlap detected for "+col)
    if full.sha256.duplicated().any():
        raise RuntimeError("Duplicate image")
    full.groupby(["split","domain","label","source","orig_split"]).size().rename("count").to_csv(out/"sources.csv")
    print("Verified. Zero exact-content or recorded family overlaps.",flush=True)
    return groups


def image_job(args):
    root,row,k,mode = args
    data=(root/row.path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=row.sha256:
        raise ValueError("File changed after audit: "+row.path)
    import io
    with Image.open(io.BytesIO(data)) as im:
        rgb=im.convert("RGB")
    if mode=="resize":
        w,h=rgb.size
        rgb=rgb.resize((w//2,h//2),Image.Resampling.BICUBIC).resize((w,h),Image.Resampling.BICUBIC)
    if mode=="blur":
        from spai_mini.preprocess import apply_dft_gaussian_blur
        rgb=apply_dft_gaussian_blur(rgb,1.)
    if mode=="jpeg50":
        from spai_mini.preprocess import apply_pil_jpeg
        rgb=apply_pil_jpeg(rgb,50)
    crops,boxes=native_crops(rgb,n=k,size=64,rng=random.Random(42),mode="texture",return_boxes=True)
    return np.stack([np.asarray(c) for c in crops]),len(set(boxes))


def pack(root,cache,key,sub,k=16,mode="clean"):
    cache.mkdir(exist_ok=True,parents=True)
    path=cache/(key+".npy")
    tmp=path.with_suffix(".partial")
    x=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.uint8,shape=(len(sub),k,64,64,3))
    items=list(sub.itertuples(index=False))
    unique=[]
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(items),64):
            for j,(c,n) in enumerate(pool.map(image_job, ((root,row,k,mode) for row in items[i:i+64]))):
                x[i+j]=c
                unique.append(n)
    x.flush()
    del x
    tmp.replace(path)
    info=dict(ids=sub.sha256.tolist(),unique=unique,mode=mode,seed=42,n=k)
    path.with_suffix(".json").write_text(json.dumps(info))
    print("Packed",key,len(items),"images",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,default=Path("verified"))
    p.add_argument("--cache",type=Path,default=Path("verified/cache"))
    a=p.parse_args()
    groups=prepare(a.root,a.out)
    for key in ("selection","calibration","test","fresh"):
        pack(a.root,a.cache,key,groups[key])
    pack(a.root,a.cache,"train",groups["train"],k=2)
