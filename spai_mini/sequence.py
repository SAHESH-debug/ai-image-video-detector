"""Short-range video evidence. Uses decoded pixels only, never container metadata."""
from pathlib import Path
import subprocess
import json
import hashlib
from functools import lru_cache
import imageio_ffmpeg
import numpy as np


def burst(path,time):
    """Bound work to 12 adjacent, identically scaled frames around an existing sample."""
    ff=[imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-v","error","-threads","2",
        "-protocol_whitelist","file,pipe","-format_whitelist","mov,matroska,webm,avi",
        "-ss",f"{max(0.,time-.20):.4f}","-i",str(Path(path).resolve(strict=True)),
        "-map","0:V:0","-an","-sn","-dn","-frames:v","12","-fps_mode","passthrough",
        "-vf","scale=320:180:flags=bicubic","-threads","1","-f","rawvideo","-pix_fmt","yuv444p","pipe:1"]
    result=subprocess.run(ff,capture_output=True,timeout=15)
    if result.returncode or len(result.stdout)<6*320*180*3:
        return None
    return np.frombuffer(result.stdout,np.uint8).reshape(-1,3,180,320).astype(np.float32)


def pool(a):
    return np.stack([a.mean(0),a.std(0),np.median(a,axis=0)],axis=0).ravel()


def block_energy(x):
    # Per-frame and per-region absolute change in 10 by 10 pixel blocks.
    return np.abs(x).reshape(len(x),16,10,30,10).mean(axis=(2,4))


def texture(x):
    y=x[:,:,1:-1,1:-1]
    residual=4*y-x[:,:,2:,1:-1]-x[:,:,:-2,1:-1]-x[:,:,1:-1,2:]-x[:,:,1:-1,:-2]
    return residual[:,:,9:-9,9:-9]


def describe_burst(data):
    """Measure detail, changes over time and how quickly those changes vary."""
    center=data[:,:,10:-10,10:-10]
    high=texture(data)
    features=[]
    for ch in range(3):
        raw=center[:,ch]
        detail=high[:,ch]
        frames=[]
        for a in (raw,detail):
            d=np.diff(a,axis=0)
            for diff in (np.diff(a,axis=2,append=a[:,:,-1:]),d,np.diff(d,axis=0)):
                blocks=block_energy(diff)
                mean=blocks.mean(axis=(1,2))
                q=np.quantile(blocks,[.10,.5,.9],axis=(1,2)).T
                # Differences relative to local activity help separate motion from noise.
                stats=np.column_stack([mean,blocks.std(axis=(1,2)),q,
                                      (q[:,2]+.1)/(q[:,1]+.1)])
                frames.extend(np.log1p(pool(stats)).tolist())
            change=block_energy(d)
            accel=block_energy(np.diff(d,axis=0))
            ratio=accel/(.1+change[:-1]+change[1:])
            frames.extend(np.quantile(ratio,[.1,.5,.9]).tolist())
        features.extend(frames)
    return np.asarray(features,dtype=np.float64)


def temporal_features(path,times):
    # Three locations well away from the ends of the clip.
    locations=np.quantile(times,[.2,.5,.8])
    parts=[]
    for t in locations:
        data=burst(path,t)
        if data is not None:
            parts.append(describe_burst(data))
    if len(parts)<2:
        return None
    return np.median(np.stack(parts),axis=0)


def pooled_features(x):
    """Scene texture and how it changes across sampled frames."""
    return np.concatenate([x.mean(0),x.std(0),np.median(x,axis=0)])

# Each row of a kernel matrix compares one whole clip to each training clip.
def kernel(a,b,gamma):
    dot=(a@b.T)/a.shape[1]
    if gamma==0:
        return dot
    distance=np.mean(a*a,axis=1)[:,None]+np.mean(b*b,axis=1)[None,:]-2*dot
    return np.exp(-gamma*np.maximum(distance,0.))


def branch_score(values,model,prefix):
    z=np.clip((values-model[prefix+"_center"])/model[prefix+"_scale"],-4.,4.)
    bank=model[prefix+"_bank"]
    weights=model[prefix+"_weights"]
    preds=[kernel(z,bank,g)@w for g,w in zip(model["gamma"],weights)]
    return np.mean(preds,axis=0)


def sequence_scores(visual,motion,previous,counts,model):
    """Combine clip texture, temporal changes and the previous frame median."""
    visual=np.atleast_2d(visual)
    motion=np.atleast_2d(motion)
    previous=np.atleast_1d(previous)
    if not (len(visual)==len(motion)==len(previous)==len(np.atleast_1d(counts))):
        raise ValueError("Inconsistent sequence batch")
    signals=np.stack([branch_score(visual,model,"visual"),
                      branch_score(motion,model,"motion"),previous],axis=1)
    combined=signals@model["mix"]-model["threshold"]
    if not np.isfinite(combined).all():
        raise ValueError("Invalid clip scores")
    # Keep the old verdict where there is strong evidence or too little usable footage.
    fallback=(np.abs(previous)>=model["strong"]) | (np.atleast_1d(counts)<3)
    return np.where(fallback,previous,combined),fallback


@lru_cache(maxsize=1)
def load_sequence_model():
    root=Path(__file__).resolve().parents[1]/"verified"
    info=json.loads((root/"sequence/policy.json").read_text(encoding="utf-8"))
    for filename,digest in info["fingerprints"].items():
        if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError("The clip classifier and previous model files do not match.")
    with np.load(root/"sequence/classifier.npz",allow_pickle=False) as f:
        return dict(f)
