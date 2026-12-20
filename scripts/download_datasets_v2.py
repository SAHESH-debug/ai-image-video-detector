"""Download, verify, stream-extract, and index balanced multi-domain datasets for 64x64 Mini-SPAI v2.

Usage:
    python scripts/download_datasets_v2.py --wave filler
    python scripts/download_datasets_v2.py --wave faces
    python scripts/download_datasets_v2.py --wave scenes
    python scripts/download_datasets_v2.py --wave unseen
    python scripts/download_datasets_v2.py --wave all
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

import pyarrow.parquet as pq
import requests
from PIL import Image


# Standard IJG JPEG luminance quantization table (zigzag/raster matching PIL quantization[0] order)
_IJG_LUMA_Q50 = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
]

MANIFEST_FIELDS = [
    "path",
    "label",
    "domain",
    "source",
    "generator",
    "orig_split",
    "format",
    "width",
    "height",
    "bytes",
    "jpeg_qf",
    "group_id",
]


def estimate_jpeg_qf(im: Image.Image) -> float | None:
    """Estimate JPEG quality factor (1-100) from Pillow luminance quantization table."""
    quant = getattr(im, "quantization", None)
    if not quant or 0 not in quant:
        return None
    qtbl = list(quant[0])
    if len(qtbl) != 64:
        return None
    if all(v == 1 for v in qtbl):
        return 100.0
    ratios = []
    for q_val, base in zip(qtbl, _IJG_LUMA_Q50):
        ratios.append((100.0 * float(q_val) - 50.0) / float(base))
    scale = sum(ratios) / len(ratios)
    if scale <= 0.0:
        return 100.0
    if scale < 100.0:
        qf = (200.0 - scale) / 2.0
    else:
        qf = 5000.0 / scale
    return round(max(1.0, min(100.0, qf)), 1)


def inspect_image_bytes(raw_bytes: bytes) -> tuple[str, int, int, float | None]:
    """Decode image header/metadata without re-encoding."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        fmt = (im.format or "UNKNOWN").upper()
        w, h = im.size
        qf = estimate_jpeg_qf(im) if fmt == "JPEG" else None
    return fmt, int(w), int(h), qf


def fmt_to_ext(fmt: str) -> str:
    fmt_u = fmt.upper()
    if fmt_u == "JPEG":
        return ".jpg"
    if fmt_u == "PNG":
        return ".png"
    if fmt_u == "WEBP":
        return ".webp"
    return ".img"


def download_file_resumable(
    url: str,
    dest: Path,
    max_retries: int = 8,
    report_every_mb: float = 16.0,
    segment_bytes: int = 16 * 1024 * 1024,
) -> Path:
    """Download URL cleanly using bounded 16 MB HTTP Range segments with stale-socket timeouts & resume."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    # Resolve redirect + size cleanly
    total = 0
    final_url = url
    supports_range = False
    for attempt in range(1, max_retries + 1):
        try:
            head = requests.head(url, headers={"User-Agent": "Mozilla/5.0"}, allow_redirects=True, timeout=(15, 25))
            head.raise_for_status()
            final_url = head.url
            total = int(head.headers.get("Content-Length", "0"))
            accept_r = str(head.headers.get("Accept-Ranges", "")).lower()
            supports_range = total > 0 and ("bytes" in accept_r or "hf.co" in final_url or "huggingface.co" in final_url)
            break
        except Exception as exc:
            wait_s = min(20, 3 * attempt)
            print(f"  [warn] HEAD attempt {attempt}/{max_retries} failed for {dest.name}: {exc}; retry in {wait_s}s", flush=True)
            time.sleep(wait_s)

    if total > 0 and part.exists() and part.stat().st_size > total:
        part.unlink(missing_ok=True)

    existing = part.stat().st_size if part.exists() else 0
    if existing > 0 and total > 0 and existing == total:
        os.replace(part, dest)
        return dest

    print(
        f"  -> GET {dest.name} ({total / (1024 ** 2):.1f} MB, start={existing / (1024 ** 2):.1f} MB, range={supports_range})",
        flush=True,
    )

    if supports_range and total > 0:
        t0 = time.time()
        session_bytes = 0
        pos = existing
        next_report = existing + int(report_every_mb * 1024 * 1024)
        while pos < total:
            end = min(total - 1, pos + segment_bytes - 1)
            expected_seg = end - pos + 1
            seg_ok = False
            for attempt in range(1, max_retries + 1):
                try:
                    # Re-resolve final_url if signed CDN token expired mid-download
                    r = requests.get(
                        url if attempt > 2 else final_url,
                        headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={pos}-{end}"},
                        timeout=(15, 30),
                        allow_redirects=True,
                    )
                    if r.status_code == 403 and final_url != url:
                        head2 = requests.head(url, headers={"User-Agent": "Mozilla/5.0"}, allow_redirects=True, timeout=(15, 25))
                        final_url = head2.url
                        r = requests.get(
                            final_url,
                            headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={pos}-{end}"},
                            timeout=(15, 30),
                            allow_redirects=True,
                        )
                    r.raise_for_status()
                    data = r.content
                    if r.status_code == 206 and r.headers.get("Content-Range") != f"bytes {pos}-{end}/{total}":
                        raise IOError("Response does not match requested byte range")
                    if r.status_code == 200 and len(data) != total:
                        raise IOError("Unexpected partial response without a byte range")
                    if len(data) != expected_seg and r.status_code == 206:
                        raise IOError(f"Short range segment: got {len(data)} vs {expected_seg}")
                    if r.status_code == 200 and len(data) == total:
                        part.write_bytes(data)
                        pos = total
                        session_bytes += total
                        seg_ok = True
                        break
                    with open(part, "ab") as f:
                        f.write(data)
                        f.flush()
                    pos += len(data)
                    session_bytes += len(data)
                    seg_ok = True
                    break
                except Exception as exc:
                    wait_s = min(20, 2 * attempt)
                    print(
                        f"  [warn] segment {pos}-{end} attempt {attempt}/{max_retries} failed ({exc}); retry in {wait_s}s",
                        flush=True,
                    )
                    time.sleep(wait_s)
            if not seg_ok:
                raise RuntimeError(f"Failed range segment {pos}-{end} for {url}")
            if pos >= next_report or pos >= total:
                dt = max(time.time() - t0, 1e-6)
                spd = (session_bytes / (1024 ** 2)) / dt
                print(f"     {pos / (1024 ** 2):6.1f} / {total / (1024 ** 2):6.1f} MB ({spd:.2f} MB/s)", flush=True)
                next_report += int(report_every_mb * 1024 * 1024)
        os.replace(part, dest)
        return dest

    # Fallback full-stream download with per-read timeout
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.time()
            downloaded_session = 0
            next_report = report_every_mb * 1024 * 1024
            with requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, stream=True, timeout=(15, 30), allow_redirects=True) as r:
                r.raise_for_status()
                total_s = int(r.headers.get("Content-Length", str(total)))
                with open(part, "wb") as f:
                    for chunk in r.iter_content(chunk_size=262144):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded_session += len(chunk)
                        if downloaded_session >= next_report or (total_s and downloaded_session >= total_s):
                            dt = max(time.time() - t0, 1e-6)
                            spd = (downloaded_session / (1024 ** 2)) / dt
                            print(
                                f"     {downloaded_session / (1024 ** 2):6.1f} / {total_s / (1024 ** 2):6.1f} MB ({spd:.2f} MB/s)",
                                flush=True,
                            )
                            next_report += report_every_mb * 1024 * 1024
            if total > 0 and part.stat().st_size != total:
                raise IOError(f"Short read on {dest.name}: got {part.stat().st_size}, expected {total}")
            os.replace(part, dest)
            return dest
        except Exception as exc:
            wait_s = min(30, 3 * attempt)
            print(f"  [warn] stream attempt {attempt}/{max_retries} failed for {dest.name}: {exc}; retry in {wait_s}s", flush=True)
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts")


def hf_resolve_url(repo_id: str, filename: str) -> str:
    return f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"


def manifest_path_for(manifests_dir: Path, task_id: str) -> Path:
    return manifests_dir / f"{task_id}.csv"


def is_task_done(manifests_dir: Path, task_id: str) -> bool:
    marker = manifests_dir / f"{task_id}.done"
    manifest = manifest_path_for(manifests_dir,task_id)
    if not marker.exists() or not manifest.exists():
        return False
    with manifest.open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    return bool(rows) and marker.read_text().strip()==f"rows={len(rows)}" and all(
        Path(r["path"]).is_file() and Path(r["path"]).stat().st_size==int(r["bytes"]) for r in rows)


def write_task_manifest(manifests_dir: Path, task_id: str, rows: list[dict]) -> None:
    manifests_dir.mkdir(parents=True, exist_ok=True)
    mpath = manifest_path_for(manifests_dir, task_id)
    tmp = mpath.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, mpath)
    (manifests_dir / f"{task_id}.done").write_text(f"rows={len(rows)}\n", encoding="utf-8")


def save_image_and_record(
    raw_bytes: bytes,
    out_path_no_ext: Path,
    label: int,
    domain: str,
    source: str,
    generator: str,
    orig_split: str,
    group_id: str = "",
) -> dict | None:
    """Validate image bytes, write untouched original bytes to disk, and return metadata record."""
    try:
        fmt, w, h, qf = inspect_image_bytes(raw_bytes)
    except Exception:
        return None
    ext = fmt_to_ext(fmt)
    out_path = out_path_no_ext.with_suffix(ext)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists() or out_path.stat().st_size != len(raw_bytes):
        staged = out_path.with_suffix(out_path.suffix+".partial")
        staged.write_bytes(raw_bytes)
        staged.replace(out_path)
    return {
        "path": out_path.as_posix(),
        "label": int(label),
        "domain": domain,
        "source": source,
        "generator": generator,
        "orig_split": orig_split,
        "format": fmt,
        "width": w,
        "height": h,
        "bytes": len(raw_bytes),
        "jpeg_qf": "" if qf is None else qf,
        "group_id": group_id,
    }


def extract_bytes_from_img_cell(cell) -> bytes | None:
    if cell is None:
        return None
    if isinstance(cell, dict):
        b = cell.get("bytes")
        return bytes(b) if b is not None else None
    if isinstance(cell, (bytes, bytearray, memoryview)):
        return bytes(cell)
    return None


def run_parquet_shard_task(
    task_id: str,
    repo_id: str,
    remote_filename: str,
    cache_dir: Path,
    manifests_dir: Path,
    row_mapper: Callable[[int, dict], dict | None],
    keep_cache: bool = False,
    local_override: Path | None = None,
) -> Path:
    """Download one parquet shard (unless already cached/extracted), map rows to saved images, delete shard."""
    if is_task_done(manifests_dir, task_id):
        print(f"[skip] {task_id} already done", flush=True)
        return manifest_path_for(manifests_dir, task_id)

    print(f"[task] {task_id} <- {repo_id}:{remote_filename}", flush=True)
    if local_override is not None and local_override.exists():
        pq_path = local_override
    else:
        pq_path = cache_dir / task_id / Path(remote_filename).name
        download_file_resumable(hf_resolve_url(repo_id, remote_filename), pq_path)

    rows: list[dict] = []
    pf = pq.ParquetFile(pq_path)
    global_idx = 0
    for batch in pf.iter_batches(batch_size=512):
        py_rows = batch.to_pylist()
        for row in py_rows:
            rec = row_mapper(global_idx, row)
            if rec is not None:
                rows.append(rec)
            global_idx += 1
    del pf

    write_task_manifest(manifests_dir, task_id, rows)
    print(f"[done] {task_id}: extracted {len(rows)} / {global_idx} images", flush=True)
    if not keep_cache and pq_path.exists():
        pq_path.unlink(missing_ok=True)
        try:
            pq_path.parent.rmdir()
        except OSError:
            pass
    return manifest_path_for(manifests_dir, task_id)


# ---------------------------------------------------------------------------
# Wave definitions
# ---------------------------------------------------------------------------

def wave_filler(root: Path, cache_dir: Path, manifests_dir: Path, keep_cache: bool) -> None:
    """Download Stage B1 MFM real filler images (~195k images from Tiny-ImageNet + ImageNet-64)."""
    # 1. Tiny-ImageNet train (check existing cached file from speed benchmark first)
    ti_cached = cache_dir / "tiny_imagenet" / "train-00000.parquet"
    ti_tasks = [
        (
            "filler_tiny_imagenet_train",
            "zh-plus/tiny-imagenet",
            "data/train-00000-of-00001-1359597a978bc4fa.parquet",
            "train",
            ti_cached if ti_cached.exists() else None,
        ),
        (
            "filler_tiny_imagenet_val",
            "zh-plus/tiny-imagenet",
            "data/valid-00000-of-00001-70d52db3c749a935.parquet",
            "val",
            None,
        ),
    ]
    for tid, repo, rfile, orig_sp, override in ti_tasks:
        def _ti_mapper(idx: int, row: dict, _sp: str = orig_sp) -> dict | None:
            raw = extract_bytes_from_img_cell(row.get("image"))
            if not raw:
                return None
            out = root / "scenes" / "real" / "tiny_imagenet" / _sp / f"ti_{_sp}_{idx:06d}"
            return save_image_and_record(
                raw, out, label=0, domain="scenes", source="tiny_imagenet", generator="real", orig_split=_sp
            )

        run_parquet_shard_task(
            tid, repo, rfile, cache_dir, manifests_dir, _ti_mapper, keep_cache=keep_cache, local_override=override
        )

    # 2. Forbu14/imagenet-64 (1 shard -> ~42,700 64x64 ImageNet real images; +110k TinyImageNet + ~42k Faces/Scenes train = ~195k MFM reals)
    for sh_idx in (0,):
        tid = f"filler_imagenet64_train_{sh_idx:05d}"
        rfile = f"data/train-{sh_idx:05d}-of-00030.parquet"

        def _in64_mapper(idx: int, row: dict, _sh: int = sh_idx) -> dict | None:
            raw = extract_bytes_from_img_cell(row.get("image"))
            if not raw:
                return None
            out = root / "scenes" / "real" / "imagenet64" / f"s{_sh:02d}_b{idx // 4000:02d}" / f"in64_s{_sh:02d}_{idx:06d}"
            return save_image_and_record(
                raw, out, label=0, domain="scenes", source="imagenet64", generator="real", orig_split="train"
            )

        run_parquet_shard_task(
            tid, "Forbu14/imagenet-64", rfile, cache_dir, manifests_dir, _in64_mapper, keep_cache=keep_cache
        )


def _fetch_sfhq_raw_sample(
    root: Path,
    manifests_dir: Path,
    n_identities: int = 80,
    per_identity: int = 10,
) -> None:
    """Download identity-disjoint 1024x1024 portraits from FaizPalwala/SFHQ-VirtualID-Raw (~800 imgs)."""
    tid = "faces_fake_sfhq_raw"
    if is_task_done(manifests_dir, tid):
        print(f"[skip] {tid} already done", flush=True)
        return

    total_target = n_identities * per_identity
    print(f"[task] {tid}: fetching {total_target} portraits ({n_identities} identities x {per_identity})", flush=True)
    out_dir = root / "faces" / "fake" / "sfhq_juggernaut_xl"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[int, int]] = []
    # Spread across 750 identities with deterministic stride 3 -> ids 0,3,6,...,747
    for k in range(n_identities):
        id_num = k * 3
        for p_num in range(per_identity):
            jobs.append((id_num, p_num))

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})

    def _download_one(id_num: int, p_num: int) -> dict | None:
        id_str = f"identity_{id_num:03d}"
        fname = f"portrait_{p_num:03d}.jpg"
        dest_base = out_dir / f"{id_str}_{fname[:-4]}"
        # Check if already extracted cleanly
        existing_jpg = dest_base.with_suffix(".jpg")
        if existing_jpg.exists() and existing_jpg.stat().st_size > 1000:
            raw = existing_jpg.read_bytes()
            return save_image_and_record(
                raw,
                dest_base,
                label=1,
                domain="faces",
                source="sfhq_virtualid_raw",
                generator="face_juggernaut_xl",
                orig_split="train",
                group_id=id_str,
            )

        url = hf_resolve_url("FaizPalwala/SFHQ-VirtualID-Raw", f"images/{id_str}/{fname}")
        for attempt in range(4):
            try:
                r = session.get(url, timeout=45)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                return save_image_and_record(
                    r.content,
                    dest_base,
                    label=1,
                    domain="faces",
                    source="sfhq_virtualid_raw",
                    generator="face_juggernaut_xl",
                    orig_split="train",
                    group_id=id_str,
                )
            except Exception:
                time.sleep(2 * (attempt + 1))
        return None

    rows: list[dict] = []
    done_cnt = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(_download_one, id_n, p_n) for id_n, p_n in jobs]
        for fut in as_completed(futures):
            done_cnt += 1
            rec = fut.result()
            if rec is not None:
                rows.append(rec)
            if done_cnt % 250 == 0 or done_cnt == len(jobs):
                dt = max(time.time() - t0, 1e-6)
                print(
                    f"  SFHQ-Raw: {done_cnt}/{len(jobs)} done ({len(rows)} valid, {done_cnt/dt:.1f} img/s)",
                    flush=True,
                )

    rows.sort(key=lambda r: r["path"])
    write_task_manifest(manifests_dir, tid, rows)
    print(f"[done] {tid}: {len(rows)} portraits saved", flush=True)


def wave_faces(root: Path, cache_dir: Path, manifests_dir: Path, keep_cache: bool) -> None:
    """Download balanced multi-source Real Faces & Fake Faces (~2.3 GB Fast Interactive profile)."""
    # 1. bitmind/celeb-a-hq (1 shard -> 5,000 full-res 1024x1024 real faces)
    for sh_idx in (0,):
        tid = f"faces_real_celebahq_{sh_idx:05d}"
        rfile = f"data/train-{sh_idx:05d}-of-00006.parquet"

        def _celeba_mapper(idx: int, row: dict, _sh: int = sh_idx) -> dict | None:
            raw = extract_bytes_from_img_cell(row.get("image"))
            if not raw:
                return None
            out = root / "faces" / "real" / "celeba_hq" / f"s{_sh:02d}" / f"celebahq_s{_sh:02d}_{idx:05d}"
            return save_image_and_record(
                raw, out, label=0, domain="faces", source="celeba_hq", generator="real", orig_split="train"
            )

        run_parquet_shard_task(
            tid, "bitmind/celeb-a-hq", rfile, cache_dir, manifests_dir, _celeba_mapper, keep_cache=keep_cache
        )

    # 2. TheKernel01/140k-Real-and-Fake-Faces (1 shard -> ~8,333 FFHQ 256px real + ~8,333 StyleGAN fake)
    face140k_shards = [
        ("faces_140k_train_00000", "data/train-00000-of-00006.parquet", "train", "00"),
    ]
    for tid, rfile, orig_sp, tag in face140k_shards:
        def _140k_mapper(idx: int, row: dict, _sp: str = orig_sp, _tag: str = tag) -> dict | None:
            raw = extract_bytes_from_img_cell(row.get("image"))
            if not raw:
                return None
            lbl = int(row.get("label", 0))
            if lbl == 0:
                out = root / "faces" / "real" / "ffhq_256" / _tag / f"ffhq_{_tag}_{idx:05d}"
                return save_image_and_record(
                    raw, out, label=0, domain="faces", source="ffhq_256", generator="real", orig_split=_sp
                )
            else:
                out = root / "faces" / "fake" / "face_stylegan" / _tag / f"sg_{_tag}_{idx:05d}"
                return save_image_and_record(
                    raw, out, label=1, domain="faces", source="140k_faces", generator="face_stylegan", orig_split=_sp
                )

        run_parquet_shard_task(
            tid,
            "TheKernel01/140k-Real-and-Fake-Faces",
            rfile,
            cache_dir,
            manifests_dir,
            _140k_mapper,
            keep_cache=keep_cache,
        )

    # 3. Eren8705/real-vs-ai-cropped-faces real_faces_celeba.zip (~9,976 MTCNN-cropped CelebA-HQ reals)
    #    Balancing tight-cropped fakes against tight-cropped reals prevents crop-framing shortcuts.
    tid_eren_real = "faces_real_eren_celeba"
    if not is_task_done(manifests_dir, tid_eren_real):
        print(f"[task] {tid_eren_real} <- Eren8705/real-vs-ai-cropped-faces:real_faces_celeba.zip", flush=True)
        zpath = cache_dir / "eren" / "real_faces_celeba.zip"
        download_file_resumable(hf_resolve_url("Eren8705/real-vs-ai-cropped-faces", "real_faces_celeba.zip"), zpath)
        rows = []
        with zipfile.ZipFile(zpath, "r") as zf:
            img_names = sorted(
                i.filename
                for i in zf.infolist()
                if not i.is_dir() and i.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            )
            out_dir = root / "faces" / "real" / "eren_celeba_cropped"
            for idx, nm in enumerate(img_names):
                raw = zf.read(nm)
                # Hold out last 2,500 strictly unseen to match unseen StyleGAN3/Frontier collages
                eff_sp = "unseen" if idx >= len(img_names) - 2500 else "train"
                out = out_dir / f"b{idx // 4000:02d}" / f"eren_real_{idx:05d}"
                rec = save_image_and_record(
                    raw,
                    out,
                    label=0,
                    domain="faces",
                    source="eren_celeba_real",
                    generator="real",
                    orig_split=eff_sp,
                )
                if rec is not None:
                    rows.append(rec)
        write_task_manifest(manifests_dir, tid_eren_real, rows)
        print(f"[done] {tid_eren_real}: extracted {len(rows)} cropped CelebA-HQ real faces", flush=True)
        if not keep_cache:
            zpath.unlink(missing_ok=True)
    else:
        print(f"[skip] {tid_eren_real} already done", flush=True)

    # 4. Eren8705/real-vs-ai-cropped-faces fake_faces.zip (SD 768/1024 + TPDNE/GAN + UNSEEN StyleGAN3 + UNSEEN Collages)
    tid_eren = "faces_fake_eren_cropped"
    if not is_task_done(manifests_dir, tid_eren):
        print(f"[task] {tid_eren} <- Eren8705/real-vs-ai-cropped-faces:fake_faces.zip", flush=True)
        zpath = cache_dir / "eren" / "fake_faces.zip"
        download_file_resumable(hf_resolve_url("Eren8705/real-vs-ai-cropped-faces", "fake_faces.zip"), zpath)
        rows = []
        with zipfile.ZipFile(zpath, "r") as zf:
            img_names = sorted(
                i.filename
                for i in zf.infolist()
                if not i.is_dir() and i.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            )
            # Inspect folder / filename stem pattern so 14,630 numbered StyleGAN + 9,884 UUID GAN
            # are separated cleanly from 5,987 Stable Diffusion (768/1024), 2,001 StyleGAN3, and 4,327 Collages.
            import re as _re
            pat_counts: dict[str, list[str]] = {}
            for nm in img_names:
                stem = Path(nm).stem
                low = stem.lower()
                if low.startswith("stylegan3_"):
                    key = "stylegan3"
                elif low.startswith("collage_fake_"):
                    key = "collage_fake"
                elif "-" in stem and len(stem) >= 32 and _re.fullmatch(r"[0-9a-fA-F-]+", stem):
                    key = "uuid_gan"
                elif _re.fullmatch(r"\d+", stem):
                    key = f"digits_len_{len(stem)}"
                else:
                    prefix = stem.split("_")[0].lower() if "_" in stem else f"other_{len(stem)}"
                    key = f"prefix_{prefix}"
                pat_counts.setdefault(key, []).append(nm)
            print("  Eren pattern counts:", {k: len(v) for k, v in sorted(pat_counts.items())}, flush=True)
            for k, v in sorted(pat_counts.items()):
                print(f"    sample[{k}]: {v[:2]}", flush=True)

            buckets: dict[str, list[str]] = {
                "face_stylegan3_unseen": [],
                "face_frontier_collage_unseen": [],
                "face_sd_hd": [],
                "face_tpdne": [],
            }
            for k, nms in pat_counts.items():
                if k == "stylegan3":
                    buckets["face_stylegan3_unseen"].extend(nms)
                elif k == "collage_fake":
                    buckets["face_frontier_collage_unseen"].extend(nms)
                elif k in ("uuid_gan",) or k.startswith("digits_len_"):
                    # Known from README: 14,630 numbered + 9,884 UUID = 24,514 GAN faces
                    buckets["face_tpdne"].extend(nms)
                elif any(tok in k for tok in ("diffusion", "sd", "stable", "768", "1024")):
                    buckets["face_sd_hd"].extend(nms)
                else:
                    buckets["face_tpdne"].extend(nms)

            print("  Eren bucket raw counts:", {k: len(v) for k, v in buckets.items()}, flush=True)

            # Keep ALL unseen StyleGAN3 and Frontier collages, all SD-HD (up to 6k), and sample 6,000 TPDNE/GAN
            keep_lists: dict[str, list[str]] = {
                "face_stylegan3_unseen": buckets["face_stylegan3_unseen"],
                "face_frontier_collage_unseen": buckets["face_frontier_collage_unseen"],
                "face_sd_hd": buckets["face_sd_hd"][:6000],
                "face_tpdne": buckets["face_tpdne"][:: max(1, len(buckets["face_tpdne"]) // 6000)][:6000],
            }
            for gen_name, nms in keep_lists.items():
                orig_sp = "unseen" if gen_name.endswith("_unseen") else "train"
                out_dir = root / "faces" / "fake" / gen_name
                for idx, nm in enumerate(nms):
                    raw = zf.read(nm)
                    # Record original filename stem as group_id for collage grouping if any
                    stem = Path(nm).stem
                    gid = "_".join(stem.split("_")[:3]) if gen_name == "face_frontier_collage_unseen" else ""
                    out = out_dir / f"b{idx // 4000:02d}" / f"{gen_name}_{idx:05d}"
                    rec = save_image_and_record(
                        raw,
                        out,
                        label=1,
                        domain="faces",
                        source="eren_cropped_faces",
                        generator=gen_name,
                        orig_split=orig_sp,
                        group_id=gid,
                    )
                    if rec is not None:
                        rows.append(rec)
        write_task_manifest(manifests_dir, tid_eren, rows)
        print(f"[done] {tid_eren}: extracted {len(rows)} faces", flush=True)
        if not keep_cache:
            zpath.unlink(missing_ok=True)
    else:
        print(f"[skip] {tid_eren} already done", flush=True)

    # 5. SFHQ-VirtualID-Raw (~800 full-res 1024x1024 Juggernaut-XL-v9 / InstantID portraits)
    _fetch_sfhq_raw_sample(root, manifests_dir, n_identities=80, per_identity=10)


def wave_scenes(root: Path, cache_dir: Path, manifests_dir: Path, keep_cache: bool) -> None:
    """Download balanced GenImage real + 6 trained + 2 unseen scene generators + COCO val2017."""
    # 1. Verify COCO val2017 manifest (if fetch_coco.py already extracted files or download cleanly if missing)
    tid_coco = "scenes_real_coco_val2017"
    coco_dir = root / "scenes" / "real" / "coco_val2017"
    if not is_task_done(manifests_dir, tid_coco):
        existing_imgs = sorted(coco_dir.glob("*.jpg")) if coco_dir.exists() else []
        if len(existing_imgs) < 4900:
            zpath = cache_dir / "coco_val2017.zip"
            download_file_resumable("http://images.cocodataset.org/zips/val2017.zip", zpath)
            coco_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                for info in zf.infolist():
                    if not info.is_dir() and info.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                        t = coco_dir / Path(info.filename).name
                        if not t.exists():
                            t.write_bytes(zf.read(info.filename))
            if not keep_cache:
                zpath.unlink(missing_ok=True)
            existing_imgs = sorted(coco_dir.glob("*.jpg"))

        rows = []
        for p in existing_imgs:
            raw = p.read_bytes()
            try:
                fmt, w, h, qf = inspect_image_bytes(raw)
            except Exception:
                continue
            rows.append(
                {
                    "path": p.as_posix(),
                    "label": 0,
                    "domain": "scenes",
                    "source": "coco_val2017",
                    "generator": "real",
                    "orig_split": "unseen",
                    "format": fmt,
                    "width": w,
                    "height": h,
                    "bytes": len(raw),
                    "jpeg_qf": "" if qf is None else qf,
                    "group_id": "",
                }
            )
        write_task_manifest(manifests_dir, tid_coco, rows)
        print(f"[done] {tid_coco}: indexed {len(rows)} COCO val2017 images", flush=True)
    else:
        print(f"[skip] {tid_coco} already done", flush=True)

    # 2. Surgical shards from naatee/genimage-subset-9
    # Each entry: (task_id, remote_parquet, expected_split, allowed_generators_or_None)
    # Note: inside train/val shards we skip Midjourney and VQDM so neither enters training.
    # Inside test-00009 we keep Midjourney ONLY (unseen), and inside test-00020 we keep VQDM ONLY (unseen).
    naatee_shards: list[tuple[str, str, str, set[str] | None]] = [
        # Surgical 7-shard subset aligned to alphabetical image_path Parquet order (~3.08 GB remaining):
        # Val shard 00001 already ~84% downloaded; contains GLIDE + Midjourney (unseen) + nature.
        # Set allowed=None so zero downloaded images are wasted; Midjourney/VQDM are auto-tagged unseen.
        ("naatee_val_00001", "data/val-00001-of-00009.parquet", "val", None),
        ("naatee_test_00000", "data/test-00000-of-00027.parquet", "test", None),
        ("naatee_test_00001", "data/test-00001-of-00027.parquet", "test", None),
        ("naatee_test_00014", "data/test-00014-of-00027.parquet", "test", None),
        ("naatee_test_00015", "data/test-00015-of-00027.parquet", "test", None),
        ("naatee_test_00019", "data/test-00019-of-00027.parquet", "test", None),
        ("naatee_test_00023", "data/test-00023-of-00027.parquet", "test", None),
    ]

    gen_norm = {
        "stable_diffusion_v_1_4": "scene_sd14",
        "stable_diffusion_v_1_5": "scene_sd15",
        "wukong": "scene_wukong",
        "ADM": "scene_adm",
        "BigGAN": "scene_biggan",
        "GLIDE": "scene_glide",
        "Midjourney": "scene_midjourney_unseen",
        "VQDM": "scene_vqdm_unseen",
        "nature": "real",
    }

    for tid, rfile, orig_sp, allowed in naatee_shards:
        def _naatee_mapper(
            idx: int,
            row: dict,
            _sp: str = orig_sp,
            _tid: str = tid,
            _allowed: set[str] | None = allowed,
        ) -> dict | None:
            gen_raw = str(row.get("generator", ""))
            if _allowed is not None and gen_raw not in _allowed:
                return None
            raw = extract_bytes_from_img_cell(row.get("image"))
            if not raw:
                return None
            lbl = int(row.get("label", 0))
            gen = gen_norm.get(gen_raw, gen_raw.lower())
            unseen = gen_raw in ("Midjourney", "VQDM")
            eff_split = "unseen" if unseen else _sp
            if lbl == 0:
                out = root / "scenes" / "real" / "imagenet_nature" / _sp / f"{_tid}_{idx:05d}"
                src = "imagenet_nature"
            else:
                out = root / "scenes" / "fake" / gen / eff_split / f"{_tid}_{idx:05d}"
                src = "genimage_subset9"
            md5 = str(row.get("md5", ""))
            return save_image_and_record(
                raw, out, label=lbl, domain="scenes", source=src, generator=gen, orig_split=eff_split, group_id=md5
            )

        run_parquet_shard_task(
            tid,
            "naatee/genimage-subset-9",
            rfile,
            cache_dir,
            manifests_dir,
            _naatee_mapper,
            keep_cache=keep_cache,
        )


def wave_unseen(root: Path, cache_dir: Path, manifests_dir: Path, keep_cache: bool) -> None:
    """Download unseen modern/in-the-wild evaluation sets (OpenFakeTiny Reddit, AIGC-Benchmark shard, DF40 val)."""
    # 1. ComplexDataLab/OpenFakeTiny reddit/test (1,250 real-world circulated images)
    def _oft_mapper(idx: int, row: dict) -> dict | None:
        raw = extract_bytes_from_img_cell(row.get("image"))
        if not raw:
            return None
        lbl_str = str(row.get("label", "")).strip().lower()
        lbl = 1 if lbl_str == "fake" else 0
        model_name = str(row.get("model", "unknown")).strip().lower().replace("/", "_")
        gen = "real" if lbl == 0 else f"openfake_{model_name}"
        out = root / "realworld_proxy" / "openfake_reddit" / ("fake" if lbl else "real") / f"oft_reddit_{idx:05d}"
        return save_image_and_record(
            raw, out, label=lbl, domain="mixed", source="openfake_reddit", generator=gen, orig_split="unseen"
        )

    run_parquet_shard_task(
        "unseen_openfaketiny_reddit",
        "ComplexDataLab/OpenFakeTiny",
        "reddit/test-00000-of-00001.parquet",
        cache_dir,
        manifests_dir,
        _oft_mapper,
        keep_cache=keep_cache,
    )

    # 2. TheKernel01/AIGC-Detection-Benchmark (test-00000-of-00060: 17 generators incl. DALLE2, SDXL, StyleGAN2, WhichFaceIsReal)
    aigc_gen_names = [
        "Real", "ADM", "BigGAN", "CycleGAN", "DALLE2", "GauGAN", "GLIDE", "Midjourney",
        "ProGAN", "SD14", "SD15", "SDXL", "StarGAN", "StyleGAN", "StyleGAN2", "VQDM",
        "WhichFaceIsReal", "Wukong",
    ]
    face_gens = {"StyleGAN", "StyleGAN2", "WhichFaceIsReal", "StarGAN"}

    def _aigc_mapper(idx: int, row: dict) -> dict | None:
        raw = extract_bytes_from_img_cell(row.get("image"))
        if not raw:
            return None
        lbl = int(row.get("label", 0))
        g_idx = int(row.get("generator", 0))
        g_raw = aigc_gen_names[g_idx] if 0 <= g_idx < len(aigc_gen_names) else f"gen_{g_idx}"
        domain = "faces" if g_raw in face_gens else "scenes"
        gen = "real" if lbl == 0 else f"aigc_{g_raw.lower()}"
        out = root / "realworld_proxy" / "aigc_bench" / g_raw.lower() / f"aigc_{idx:05d}"
        return save_image_and_record(
            raw, out, label=lbl, domain=domain, source="aigc_benchmark", generator=gen, orig_split="unseen"
        )

    run_parquet_shard_task(
        "unseen_aigc_bench_00000",
        "TheKernel01/AIGC-Detection-Benchmark",
        "data/test-00000-of-00060.parquet",
        cache_dir,
        manifests_dir,
        _aigc_mapper,
        keep_cache=keep_cache,
    )

    # Skip redundant DF40 train/val download in Fast Interactive mode (OpenFakeTiny Reddit + AIGC-Bench give broad unseen coverage)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download and extract Mini-SPAI v2 multi-domain datasets.")
    p.add_argument("--wave", choices=["filler", "faces", "scenes", "unseen", "all"], required=True)
    p.add_argument("--root", type=Path, default=Path("data/raw_v2"))
    p.add_argument("--keep-cache", action="store_true", help="Keep intermediate .parquet/.zip files after extraction.")
    p.add_argument("--only-cached-ti", action="store_true", help="Extract only already-cached Tiny-ImageNet train parquet offline.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root: Path = args.root
    cache_dir = root / "_meta_cache"
    manifests_dir = root / "_manifests"
    root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    if args.only_cached_ti:
        ti_cached = cache_dir / "tiny_imagenet" / "train-00000.parquet"
        if not ti_cached.exists():
            raise FileNotFoundError(f"Cached parquet not found: {ti_cached}")
        def _ti_mapper(idx: int, row: dict) -> dict | None:
            raw = extract_bytes_from_img_cell(row.get("image"))
            if not raw:
                return None
            out = root / "scenes" / "real" / "tiny_imagenet" / "train" / f"ti_train_{idx:06d}"
            return save_image_and_record(
                raw, out, label=0, domain="scenes", source="tiny_imagenet", generator="real", orig_split="train"
            )
        run_parquet_shard_task(
            "filler_tiny_imagenet_train",
            "zh-plus/tiny-imagenet",
            "data/train-00000-of-00001-1359597a978bc4fa.parquet",
            cache_dir,
            manifests_dir,
            _ti_mapper,
            keep_cache=args.keep_cache,
            local_override=ti_cached,
        )
        return 0

    waves = ["filler", "faces", "scenes", "unseen"] if args.wave == "all" else [args.wave]
    for w in waves:
        print(f"\n=== Running download wave: {w} ===", flush=True)
        if w == "filler":
            wave_filler(root, cache_dir, manifests_dir, keep_cache=args.keep_cache)
        elif w == "faces":
            wave_faces(root, cache_dir, manifests_dir, keep_cache=args.keep_cache)
        elif w == "scenes":
            wave_scenes(root, cache_dir, manifests_dir, keep_cache=args.keep_cache)
        elif w == "unseen":
            wave_unseen(root, cache_dir, manifests_dir, keep_cache=args.keep_cache)

    usage = shutil.disk_usage(root.resolve())
    print(f"\nDisk free on {root.resolve().drive}: {usage.free / (1024 ** 3):.2f} GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
