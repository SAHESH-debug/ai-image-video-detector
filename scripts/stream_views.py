"""Make matched 16:9 examples without mixing content across original images.

Generate three panning frames per source, starting a new closed GOP per source.
Keep the last decoded frame as a lossless screenshot. These are simulations.
"""
import argparse
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import imageio_ffmpeg
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spai_mini.ensemble import ImageEnsemble
from spai_mini.media_model import regions, describe
from spai_mini.utils import resolve_device


def encode(images, dims, crf, vp9):
    w, h = dims
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    base = [exe, "-nostdin", "-v", "error", "-threads", "3"]
    fmt = "ivf" if vp9 else "h264"
    codec = (["-c:v","libvpx-vp9","-b:v","0","-deadline","realtime","-cpu-used","6",
              "-lag-in-frames","0","-auto-alt-ref","0"] if vp9 else
             ["-c:v","libx264","-preset","veryfast","-bf","0","-sc_threshold","0",
              "-x264-params","open-gop=0:rc-lookahead=0"])
    enc = base + ["-f","rawvideo","-pixel_format","rgb24","-video_size",f"{w}x{h}",
                  "-i","pipe:0","-pix_fmt","yuv420p"] + codec + [
                  "-crf",str(crf),"-g","3","-keyint_min","3","-threads","4","-f",fmt,"pipe:1"]
    dec = base + ["-f",fmt,"-i","pipe:0","-vf","select=eq(mod(n\\,3)\\,2)",
                  "-fps_mode","passthrough","-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
    data = subprocess.check_output(enc, input=b"".join(images), timeout=120)
    raw = subprocess.check_output(dec, input=data, timeout=120)
    return np.frombuffer(raw,np.uint8).reshape(len(images),h,w,3)


def prepare(job):
    path, digest, dims, index, also_clean = job
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError(f"Input changed since audit: {path}")
    with Image.open(io.BytesIO(raw)) as f:
        rgb = ImageOps.exif_transpose(f).convert("RGB")
    w,h = dims
    step = [1,2,4,6][index%4]
    wide = ImageOps.fit(rgb,(w+2*step,h),method=Image.Resampling.BICUBIC)
    frames = b"".join(wide.crop((i,0,i+w,h)).tobytes() for i in (0,step,2*step))
    return frames, regions(rgb)[0] if also_clean else None


def rendered(job):
    image, index = job
    rgb = Image.fromarray(image)
    scale = [1.,1.25,1.5,1.75,.8][index%5]
    if scale != 1.:
        rgb = rgb.resize(tuple(round(k*scale) for k in rgb.size),Image.Resampling.BICUBIC)
    return regions(rgb)[0]


def build(root, cache, split, model, dev):
    manifest = "unseen" if split=="external" else split
    frame=pd.read_csv(root/"verified/v2"/(manifest+".csv"))
    held = split in {"test","external"}
    if split=="external":
        frame=frame[frame.source.isin(["aigc_benchmark","openfake_reddit"])]
        frame=frame.groupby(["source","label"], group_keys=False).sample(200,random_state=631)
        frame=frame.sample(frac=1.,random_state=576).reset_index(drop=True)
    elif held:
        # Matched, pre-specified sample, separate from the 'fresh' benchmark.
        frame=frame.groupby(["domain","label"], group_keys=False).sample(100,random_state=851)
        frame=frame.sample(frac=1.,random_state=576).reset_index(drop=True)
    else:
        with np.load(cache/(split+".npz"),allow_pickle=False) as original:
            frame=frame.set_index("sha256").loc[original["ids"]].reset_index()
            if not np.array_equal(frame.label.to_numpy(),original["y"]):
                raise ValueError("Label mismatch")
    output=cache/(split+"_stream.npz")
    if output.exists():
        raise FileExistsError(output)
    parts=[]
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(frame),48):
            pos=i//48
            dims=(640,360) if held else [(480,270),(640,360),(384,216)][pos%3]
            crf= [28,36,40][pos%3] if held else [20,28,23,32,26][pos%5]
            jobs=[(root/r.path,r.sha256,dims,r.Index,held) for r in frame.iloc[i:i+48].itertuples()]
            clips, originals = zip(*pool.map(prepare,jobs))
            decoded=encode(clips,dims,crf,held)
            crops=list(pool.map(rendered,zip(decoded,range(i,i+len(decoded)))))
            x=np.stack([np.stack(crops),np.stack(originals)],axis=1) if held else np.stack(crops)[:,None]
            vectors=np.concatenate([describe(model,b.to(dev)) for b in torch.from_numpy(x).flatten(0,1).split(16)])
            parts.append(vectors.reshape(len(clips),x.shape[1],-1))
            if i%480==0:
                print(split,i,len(frame),flush=True)
    np.savez(output,x=np.concatenate(parts),y=frame.label.to_numpy(),ids=frame.sha256.to_numpy(str),
             sources=frame.source.to_numpy(str))
    print('Saved',split,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--splits",nargs="+",default=["train","selection","calibration","fresh","test","external"])
    args=p.parse_args()
    dev=resolve_device()
    net=ImageEnsemble(args.root/"verified/v2",dev)
    for split in args.splits:
        build(args.root,args.cache,split,net,dev)
