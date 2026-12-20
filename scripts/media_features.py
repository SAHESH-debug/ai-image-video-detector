"""Extract CNN descriptors from the audited data and matched degraded versions."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import io
from concurrent.futures import ThreadPoolExecutor

import imageio_ffmpeg
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spai_mini.ensemble import ImageEnsemble
from spai_mini.utils import resolve_device
from spai_mini.media_model import regions, describe
from spai_mini.preprocess import apply_pil_jpeg


def transcode(frames, quality):
    """Simulate intra-frame AVC compression with 4:2:0 chroma. No temporal leakage."""
    ff = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-threads", "3"]
    first = ff + ["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "384x384",
                  "-i", "pipe:0", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast",
                  "-crf", str(quality), "-g", "1", "-threads", "3", "-f", "h264", "pipe:1"]
    second = ff + ["-f", "h264", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = b"".join(f.tobytes() for f in frames)
    compressed = subprocess.check_output(first, input=raw, timeout=90)
    decoded = subprocess.check_output(second, input=compressed, timeout=90)
    return np.frombuffer(decoded, np.uint8).reshape(len(frames),384,384,3)


def distort(im, index):
    w, h = im.size
    factor = [0.5, 0.75, 1.25, 1.5][index % 4]
    small = im.resize((int(w * factor), int(h * factor)), Image.Resampling.BICUBIC)
    if factor < 1:
        small = small.resize((w, h), Image.Resampling.BICUBIC)
    return small


def image_views(item):
    path, digest, index = item
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError("Image changed after dataset audit")
    with Image.open(io.BytesIO(data)) as src:
        im = src.convert("RGB")
    view = ImageOps.fit(im, (384,384), method=Image.Resampling.BICUBIC)
    return [regions(a)[0] for a in (im, apply_pil_jpeg(im, 50 + index % 39), distort(im,index))], view


def screen_views(item):
    data, index = item
    im = Image.fromarray(data)
    scaled = im.resize((512,512), Image.Resampling.BICUBIC)
    return [regions(im)[0], regions(apply_pil_jpeg(scaled, 65 + index % 28))[0]]


def main(root, cache, splits):
    cache.mkdir(parents=True,exist_ok=True)
    dev = resolve_device()
    folder = root / "verified/v2"
    model = ImageEnsemble(folder, dev)
    for split in splits:
        data = pd.read_csv(folder / (split + ".csv")).sample(frac=1,random_state=775).reset_index(drop=True)
        if split == "train":
            data = data.iloc[:3200]
        parts = []
        print(split,len(data),flush=True)
        with ThreadPoolExecutor(4) as pool:
            for i in range(0,len(data),64):
                chunk = data.iloc[i:i+64]
                jobs = [(root / row.path,row.sha256,row.Index) for row in chunk.itertuples()]
                orig, frames = zip(*pool.map(image_views,jobs))
                q = [20,26,31,24][i//64 % 4]
                avc = transcode(frames, q)
                more = list(pool.map(screen_views,zip(avc,chunk.index)))
                all_x = torch.from_numpy(np.stack([a+b for a,b in zip(orig,more)]))
                feat = np.concatenate([describe(model,x.to(dev)) for x in all_x.flatten(0,1).split(16)])
                parts.append(feat.reshape(len(orig),5,-1))
                if i % 320 == 0:
                    print(split,i,feat.shape,flush=True)
        np.savez(cache / (split + ".npz"), x=np.concatenate(parts), y=data.label.to_numpy(),
                 ids=data.sha256.to_numpy(str), domain=data.domain.to_numpy(str),
                 modes=["original","jpeg","resize","avc","screen"])
        print("Saved",split,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--splits",nargs="+",default=["selection","calibration","train","fresh"])
    args=p.parse_args()
    main(args.root,args.cache,args.splits)
