"""Consistent sampling and compression probes for training and uploads."""
import subprocess
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageOps

from spai_mini.preprocess import apply_pil_jpeg


def distinct_samples(samples, usable):
    prior=[]
    for time, im in samples:
        if not usable(im)[0]:
            continue
        gray=np.array(im.convert("L").resize((24,24)))
        if any(np.mean(abs(gray.astype(float)-other))<1.5 for other in prior):
            continue
        prior.append(gray)
        yield time,im,gray


def screenshot_copy(avc):
    return apply_pil_jpeg(avc.resize((960,540),Image.Resampling.BICUBIC),80)


def match_compression(frames):
    """Apply identical rescaling and H.264 settings to both labels, within one clip."""
    ff=[imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-threads","2","-nostdin"]
    rgb=[ImageOps.fit(x,(640,360),method=Image.Resampling.BICUBIC) for x in frames]
    encoded=subprocess.check_output(ff+["-f","rawvideo","-pixel_format","rgb24",
        "-video_size","640x360","-i","pipe:0","-pix_fmt","yuv420p","-c:v","libx264",
        "-preset","veryfast","-crf","25","-threads","2","-g","1","-f","h264","pipe:1"],
        input=b"".join(im.tobytes() for im in rgb),timeout=30)
    raw=subprocess.check_output(ff+["-f","h264","-i","pipe:0","-f","rawvideo",
        "-pix_fmt","rgb24","pipe:1"],input=encoded,timeout=30)
    return [Image.fromarray(x) for x in np.frombuffer(raw,np.uint8).reshape(len(rgb),360,640,3)]
