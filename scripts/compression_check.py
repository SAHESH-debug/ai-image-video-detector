"""Make a separate H.264 copy of each audit clip for the paired stress test."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import imageio_ffmpeg


def transcode(row,bank,dest):
    name=row["id"]+".mp4"
    src=bank/"audit/clips"/name
    if hashlib.sha256(src.read_bytes()).hexdigest()!=row["sha256"]:
        raise ValueError("Original clip changed")
    out=dest/"clips"/name
    if not out.is_file():
        tmp=out.with_suffix(".tmp.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-v","error","-threads","2",
                        "-i",str(src),"-an","-vf","scale=-2:360:flags=bicubic","-c:v","libx264",
                        "-threads","2","-preset","fast","-crf","25","-pix_fmt","yuv420p",str(tmp)],
                       check=True,timeout=70)
        tmp.replace(out)
    result={k:row[k] for k in ("source_id","id","model","label")}
    return dict(result,source_sha256=row["sha256"],sha256=hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    (args.out/"clips").mkdir(exist_ok=True,parents=True)
    manifest=Path(__file__).resolve().parents[1]/"verified/youtube/audit.jsonl"
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(lambda line:transcode(json.loads(line),args.bank,args.out),
                           manifest.read_text().splitlines()))
    (args.out/"downloads.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
