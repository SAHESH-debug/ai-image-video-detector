"""Calibrated image and clip decisions. All decoding and scoring runs locally."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
import hashlib
import io
import json
import re
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageOps
import torch

from spai_mini.media_model import describe, regions
from spai_mini.source_heads import predict
from spai_mini.clip_adapter import combined_score, screenshot_verdict
from spai_mini.video_views import match_compression, screenshot_copy
from spai_mini.sequence import load_sequence_model, pooled_features, sequence_scores, temporal_features

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Frame:
    time: float
    score: float
    limited: bool
    previous: float | None = None
    descriptor: np.ndarray | None = field(default=None,repr=False,compare=False)


@dataclass(frozen=True)
class Review:
    title: str
    strength: str
    kind: str
    note: str
    summary: str
    frames: tuple[Frame, ...] = ()


@lru_cache(maxsize=2)
def load_rule(mode):
    if mode not in {"photo", "video"}:
        raise ValueError("Choose a known input source.")
    folder = ROOT / "verified/sources"
    info = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    policy = ROOT / "verified/v2/policy.json"
    if hashlib.sha256(policy.read_bytes()).hexdigest() != info["policy_sha256"]:
        raise ValueError("Detector settings changed. Restore the matching model files.")
    spec = info[mode]
    file = folder / (mode + ".npz")
    if hashlib.sha256(file.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("The media classifier file needs to be restored.")
    with np.load(file, allow_pickle=False) as data:
        return spec, {k: data[k] for k in data.files}


def decision_values(features, mode):
    spec, params = load_rule(mode)
    scores = predict(features, params) - spec["threshold"]
    if mode=="video":
        rule, adapter = video_adapter()
        scores = combined_score(features,scores,adapter,rule) - rule["threshold"]
    if not np.isfinite(scores).all():
        raise ValueError("The detector could not read this image.")
    return scores


@lru_cache(maxsize=1)
def video_adapter():
    folder = ROOT / "verified/youtube"
    rule = json.loads((folder/"rule.json").read_text(encoding="utf-8"))
    path = folder/"adapter.npz"
    if (rule["old_sha256"]!=load_rule("video")[0]["sha256"] or
            rule["sha256"]!=hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError("Please restore the matching video classifier files.")
    with np.load(path,allow_pickle=False) as f:
        return rule,dict(f)


def usable(rgb):
    """Exclude empty or nearly featureless media. Flag small or smooth uploads."""
    w, h = rgb.size
    if w*h > 80_000_000 or max(w,h) > 100*min(w,h):
        raise ValueError("Please crop this image before checking it.")
    if min(w, h) < 64:
        return False, True
    gray = rgb.convert("L")
    gray.thumbnail((640,640))
    a = np.asarray(gray, dtype=np.float32)
    dx = np.abs(np.diff(a, axis=1))
    dy = np.abs(np.diff(a, axis=0))
    edges = (np.mean(dx > 3) + np.mean(dy > 3)) * .5
    enough = a.std() >= 3 and edges >= .006
    return bool(enough), bool(min(w, h) < 128 or edges < .06)


def score_frame(detector, im, mode, timestamp=0.):
    rgb = ImageOps.exif_transpose(im).convert("RGB")
    ok, limited = usable(rgb)
    if not ok:
        return None
    crops, count = regions(rgb)
    if count < 4:
        return None
    device = next(detector.parameters()).device
    features = describe(detector,torch.from_numpy(crops[:count]).unsqueeze(0).to(device))
    before=None
    if mode=="video":
        spec,params=load_rule(mode)
        before=float(predict(features,params)[0]-spec["threshold"])
    return Frame(timestamp, float(decision_values(features,mode)[0]), limited, before,features[0])


def check_weak_reversal(detector, image, frame):
    """Recheck a single weak reversal. Different encodings are not extra votes."""
    if frame.previous is None or (frame.previous>=0)==(frame.score>=0):
        return frame,False
    weak=video_adapter()[0]["weak"]
    if abs(frame.score)>weak:
        return frame,False
    rgb=ImageOps.exif_transpose(image).convert("RGB")
    compressed=match_compression([rgb])[0]
    copies=(compressed,screenshot_copy(compressed))
    scores=[frame.score]
    for view in copies:
        check=score_frame(detector,view,"video")
        if check is not None:
            scores.append(check.score)
    val,reverted=screenshot_verdict(frame.previous,np.asarray(scores),weak)
    return Frame(frame.time,float(val),frame.limited,frame.previous),bool(reverted)


def video_samples(file):
    """Seek within the local file. Ignore audio, subtitles, attachments and network URLs."""
    path = Path(file).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in {".mp4",".webm",".mov",".mkv",".m4v",".avi"}:
        raise ValueError("Choose an MP4, WebM, MOV, MKV, M4V or AVI clip.")
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    base = [exe, "-nostdin", "-hide_banner", "-threads", "2", "-protocol_whitelist", "file,pipe",
            "-format_whitelist", "mov,matroska,webm,avi"]
    # The MOV demuxer has the registered name mov,mp4,m4a,3gp,3g2,mj2.
    probe = subprocess.run(base + ["-i",str(path)], capture_output=True,timeout=12)
    info = probe.stderr.decode(errors="replace")
    match = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)",info)
    if not match or "Video:" not in info:
        raise ValueError("This clip has no readable video track or duration. Try an MP4 export.")
    duration = sum(float(n)*m for n,m in zip(match.groups(),(3600,60,1)))
    if duration <= 0:
        raise ValueError("The clip has no decodable frames.")
    samples = min(7,max(1,int(duration*3)))
    seen = set()
    for t in (np.arange(samples)+.5)*duration/samples:
        cmd = base + ["-v","error","-ss",f"{t:.4f}","-i",str(path),"-map","0:V:0",
                      "-frames:v","1","-an","-sn","-dn","-vf",
                      "scale=w='min(1280,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease",
                      "-threads","1","-f","image2pipe","-vcodec","png","pipe:1"]
        decoded = subprocess.run(cmd, capture_output=True, timeout=15)
        if decoded.returncode or not decoded.stdout:
            continue
        key = hashlib.sha256(decoded.stdout).digest()
        if key in seen:
            continue
        seen.add(key)
        with Image.open(io.BytesIO(decoded.stdout)) as img:
            yield float(t), img.convert("RGB")


def conclude(frames, mode, summary, clip=False, *, unstable=False):
    if not frames:
        return Review("Insufficient detail", "No verdict", "neutral",
                      "Try a larger, sharper frame with visible texture. Blank or tiny uploads cannot support a real or AI call.",
                      summary)
    spec,_ = video_adapter() if mode=="video" else load_rule(mode)
    vals = np.array([f.score for f in frames])
    typical = float(np.median(vals))
    ai = typical >= 0
    support = int(np.sum((vals >= 0) == ai))
    divided = clip and (support/len(vals) < .75 or len(vals) < 3)
    reference = typical + spec.get("threshold",0.) - spec.get("reference_threshold",0.)
    weak = (min(abs(typical), abs(reference)) <= spec["weak"] or typical*reference < 0
            or any(f.limited for f in frames) or divided or unstable)
    strength = "Low confidence" if weak else "Moderate signal" if mode=="video" or abs(typical) < spec["strong"] else "Strong signal"
    label = "AI-generated" if ai else "real"
    title = ("Leans " if weak else "Likely ") + label
    if clip:
        summary = f"{support} of {len(vals)} sampled frames lean {label}."
        if len(vals)<3:
            note = "Too few different frames for a reliable clip verdict. Try a longer section with movement."
        elif divided:
            note = "The frames disagree. Review the breakdown or check a shorter scene."
        else:
            note = "This checks individual frames. Compression, edits and changes between scenes can affect the result."
    elif mode=="video":
        note = "Compression can hide detail. Try a nearby frame or compare several frames using the clip option."
    else:
        note = "Use the original file when possible. For a video screenshot, choose YouTube frames."
    if unstable:
        note = "A compressed or JPEG copy gave a different result. Check another frame or upload a short clip."
    elif weak and not clip:
        note = ("Limited texture makes this a weak result. " if frames[0].limited else "The model has little evidence for this call. ") + note
    return Review(title, strength, "ai" if ai else "real", note, summary, tuple(frames))


def review_clip(path, frames):
    """Compare the clip as a whole. Keep the frame readings as separate diagnostics."""
    original=conclude(frames,"video","No usable video frames.",clip=True)
    if len(frames)<3:
        return original
    model=load_sequence_model()
    prior=float(np.median([f.score for f in frames]))
    if abs(prior)>=model["strong"]:
        return replace(original,note="The frame scores give a clear signal. This result uses the sampled frames alone.")
    try:
        motion=temporal_features(path,[f.time for f in frames])
    except (OSError,subprocess.SubprocessError):
        motion=None
    if motion is None:
        return replace(original,title="Leans "+("AI-generated" if prior>=0 else "real"),
                       strength="Low confidence",
                       note="Adjacent frames could not be read. Only the still frames were checked.")
    visual=pooled_features(np.stack([f.descriptor for f in frames]))
    score=float(sequence_scores(visual,motion,prior,len(frames),model)[0][0])
    ai=score>=0
    disagree=ai!=(prior>=0)
    weak=disagree or abs(score)<=model["weak"] or any(f.limited for f in frames)
    count=sum(f.score>=0 for f in frames)
    summary=f"Frame-only checks flagged {count} of {len(frames)} frames as AI."
    note=("Motion and texture across the clip changed the frame-only verdict. Check another scene."
          if disagree else "This verdict combines the individual frames with motion and texture across the clip.")
    return Review(("Leans " if weak else "Likely ")+("AI-generated" if ai else "real"),
                  "Low confidence" if weak else "Moderate signal",
                  "ai" if ai else "real",note,summary,tuple(frames))
