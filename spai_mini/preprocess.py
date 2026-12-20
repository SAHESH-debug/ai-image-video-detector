"""Label-independent 64x64 preprocessing pipeline for Mini-SPAI v2.

All transformations are purely image-driven (no label parameter anywhere):
    1. reencode_stage: full-resolution JPEG / single-frame H.264 re-encoding
    2. native_crops / resize_whole: unscaled 64x64 patches (or randomized resampler resize)
    3. degrade_stage: frequency-domain DFT Gaussian blur and hand-coded unsharp mask
    4. to_tensor64: normalized float32 [0, 1] (3, 64, 64) tensor conversion
"""

from __future__ import annotations

import io
import logging
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, overload

import numpy as np
import torch
from PIL import Image

from spai_mini.fft_utils import filter_image, gaussian_blur_dft, low_pass_mask

logger = logging.getLogger(__name__)

RNGType = random.Random | np.random.Generator | None

RESAMPLERS: tuple[Image.Resampling, ...] = (
    Image.Resampling.BOX,
    Image.Resampling.BILINEAR,
    Image.Resampling.BICUBIC,
    Image.Resampling.LANCZOS,
)


def _rand_float(rng: RNGType, low: float = 0.0, high: float = 1.0) -> float:
    if rng is None:
        return random.uniform(low, high)
    if isinstance(rng, np.random.Generator):
        return float(rng.uniform(low, high))
    return rng.uniform(low, high)


def _rand_int(rng: RNGType, low: int, high: int) -> int:
    """Inclusive random integer in [low, high]."""
    if low >= high:
        return int(low)
    if rng is None:
        return random.randint(low, high)
    if isinstance(rng, np.random.Generator):
        return int(rng.integers(low, high + 1))
    return rng.randint(low, high)


def _rand_choice(rng: RNGType, seq: tuple[Any, ...] | list[Any]) -> Any:
    idx = _rand_int(rng, 0, len(seq) - 1)
    return seq[idx]


def _resolve_ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg executable not found on PATH and imageio-ffmpeg is unavailable."
        ) from exc


def apply_pil_jpeg(img: Image.Image, quality: int) -> Image.Image:
    """Re-encode an RGB PIL image as JPEG in memory at `quality` (1..100)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def apply_h264_single_frame(img: Image.Image, crf: int = 28) -> Image.Image:
    """Single-frame H.264 compression round-trip via ffmpeg (-pix_fmt yuv420p)."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    ffmpeg_exe = _resolve_ffmpeg_exe()

    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        src_path = td / "in.ppm"
        mp4_path = td / "enc.mp4"
        out_path = td / "dec.ppm"
        # PPM has zero compression overhead when passing raw RGB frames to ffmpeg.
        rgb.save(src_path, format="PPM")

        enc_cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "image2",
            "-c:v",
            "ppm",
            "-i",
            str(src_path),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-crf",
            str(int(crf)),
            "-preset",
            "superfast",
            "-pix_fmt",
            "yuv420p",
            "-frames:v",
            "1",
            str(mp4_path),
        ]
        subprocess.run(enc_cmd, check=True)

        dec_cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-frames:v",
            "1",
            "-f",
            "image2",
            "-c:v",
            "ppm",
            str(out_path),
        ]
        subprocess.run(dec_cmd, check=True)

        with Image.open(out_path) as decoded:
            rec = decoded.convert("RGB")
            if rec.size != (orig_w, orig_h):
                rec = rec.crop((0, 0, orig_w, orig_h))
            return rec


def apply_dft_gaussian_blur(img: Image.Image, sigma: float) -> Image.Image:
    """Apply frequency-domain 2D Gaussian blur of std `sigma` via `dft2`."""
    if sigma <= 0.0:
        return img.convert("RGB")
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)
    blurred = gaussian_blur_dft(x, sigma=float(sigma)).permute(1, 2, 0).numpy()
    out_u8 = np.clip(np.round(blurred * 255.0), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB")


def reencode_stage(
    img: Image.Image,
    rng: RNGType = None,
    p_jpeg: float = 0.5,
    p_h264: float = 0.2,
    jpeg_range: tuple[int, int] = (40, 95),
    crf_range: tuple[int, int] = (20, 35),
) -> Image.Image:
    """Apply full-resolution random JPEG or H.264 re-encoding before crop/resize.

    Probabilities (shared identically by real and fake images):
        - [0, p_jpeg): JPEG at quality uniform integer in jpeg_range
        - [p_jpeg, p_jpeg + p_h264): single-frame H.264 at CRF uniform integer in crf_range
        - otherwise: unchanged RGB image
    """
    rgb = img.convert("RGB")
    u = _rand_float(rng, 0.0, 1.0)
    if u < p_jpeg:
        q = _rand_int(rng, jpeg_range[0], jpeg_range[1])
        return apply_pil_jpeg(rgb, quality=q)
    if u < p_jpeg + p_h264:
        crf = _rand_int(rng, crf_range[0], crf_range[1])
        return apply_h264_single_frame(rgb, crf=crf)
    return rgb


@overload
def degrade_stage(
    img_or_tensor: Image.Image,
    rng: RNGType = None,
    blur_p: float = 0.3,
    sharpen_p: float = 0.3,
    blur_sigma_range: tuple[float, float] = (0.3, 1.5),
    sharpen_amount_range: tuple[float, float] = (0.3, 1.5),
    sharpen_sigma_range: tuple[float, float] = (0.5, 1.2),
) -> Image.Image: ...


@overload
def degrade_stage(
    img_or_tensor: torch.Tensor,
    rng: RNGType = None,
    blur_p: float = 0.3,
    sharpen_p: float = 0.3,
    blur_sigma_range: tuple[float, float] = (0.3, 1.5),
    sharpen_amount_range: tuple[float, float] = (0.3, 1.5),
    sharpen_sigma_range: tuple[float, float] = (0.5, 1.2),
) -> torch.Tensor: ...


def degrade_stage(
    img_or_tensor: Image.Image | torch.Tensor,
    rng: RNGType = None,
    blur_p: float = 0.3,
    sharpen_p: float = 0.3,
    blur_sigma_range: tuple[float, float] = (0.3, 1.5),
    sharpen_amount_range: tuple[float, float] = (0.3, 1.5),
    sharpen_sigma_range: tuple[float, float] = (0.5, 1.2),
) -> Image.Image | torch.Tensor:
    """Apply optional DFT Gaussian blur and/or hand-coded unsharp mask equally to both classes.

    Formula (unsharp mask):
        x_sharp = clamp(x + a * (x - gaussian_blur_dft(x, sigma)), 0, 1)
    Both blur and sharpen can trigger independently in the same call.
    """
    is_pil = isinstance(img_or_tensor, Image.Image)
    if is_pil:
        arr = np.asarray(img_or_tensor.convert("RGB"), dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    else:
        x = img_or_tensor.to(dtype=torch.float32).clone()

    if _rand_float(rng, 0.0, 1.0) < blur_p:
        sigma_b = _rand_float(rng, blur_sigma_range[0], blur_sigma_range[1])
        x = gaussian_blur_dft(x, sigma=sigma_b)

    if _rand_float(rng, 0.0, 1.0) < sharpen_p:
        amount = _rand_float(rng, sharpen_amount_range[0], sharpen_amount_range[1])
        sigma_s = _rand_float(rng, sharpen_sigma_range[0], sharpen_sigma_range[1])
        low = gaussian_blur_dft(x, sigma=sigma_s)
        x = (x + amount * (x - low)).clamp(0.0, 1.0)

    if is_pil:
        out_u8 = np.clip(np.round(x.permute(1, 2, 0).cpu().numpy() * 255.0), 0.0, 255.0).astype(
            np.uint8
        )
        return Image.fromarray(out_u8, mode="RGB")
    return x


def _ensure_min_side(img: Image.Image, size: int) -> tuple[Image.Image, bool]:
    """Upscale ONLY images whose shorter side < size using BICUBIC, preserving aspect ratio."""
    rgb = img if img.mode=="RGB" else img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > 100 * min(w, h) or w*h > 80_000_000:
        raise ValueError("Image too large or too narrow. Crop the image before uploading.")
    if min(w, h) >= size:
        return rgb, False
    scale = float(size) / float(min(w, h))
    new_w = max(size, int(round(w * scale)))
    new_h = max(size, int(round(h * scale)))
    logger.info(
        "native_crops upscaling image with short side < %d (%dx%d -> %dx%d)",
        size,
        w,
        h,
        new_w,
        new_h,
    )
    return rgb.resize((new_w, new_h), resample=Image.Resampling.BICUBIC), True


def _local_gradient_energy(gray: np.ndarray, x0: int, y0: int, size: int, clip_sq: float = 0.25) -> float:
    """Compute clipped mean squared spatial gradient energy for candidate patch (x0, y0)."""
    patch = gray[y0 : y0 + size, x0 : x0 + size]
    dx = patch[:, 1:] - patch[:, :-1]
    dy = patch[1:, :] - patch[:-1, :]
    gx = np.minimum(dx * dx, clip_sq)
    gy = np.minimum(dy * dy, clip_sq)
    return float(0.5 * (np.mean(gx) + np.mean(gy)))


@overload
def native_crops(
    img: Image.Image,
    n: int,
    size: int = 64,
    rng: RNGType = None,
    mode: str = "random",
    return_boxes: bool = False,
    max_candidates: int = 128,
) -> list[Image.Image]: ...


@overload
def native_crops(
    img: Image.Image,
    n: int,
    size: int = 64,
    rng: RNGType = None,
    mode: str = "random",
    return_boxes: bool = True,
    max_candidates: int = 128,
) -> tuple[list[Image.Image], list[tuple[int, int, int, int]]]: ...


def native_crops(
    img: Image.Image,
    n: int,
    size: int = 64,
    rng: RNGType = None,
    mode: str = "random",
    return_boxes: bool = False,
    max_candidates: int = 128,
) -> list[Image.Image] | tuple[list[Image.Image], list[tuple[int, int, int, int]]]:
    """Extract `n` unscaled `size x size` crops from `img` at native pixel resolution.

    Args:
        mode: "random" draws `n` uniform random offsets;
              "texture" draws `min(4 * n, max_candidates)` candidates, scores local
              gradient energy with per-pixel outlier cap, and keeps the top `n`
              most textured crops with light spatial de-duplication when space allows.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if mode not in ("random", "texture"):
        raise ValueError(f"Unsupported crop mode '{mode}'; choose 'random' or 'texture'.")

    work_img, _ = _ensure_min_side(img, size=size)
    w, h = work_img.size
    max_x = w - size
    max_y = h - size

    boxes: list[tuple[int, int, int, int]] = []
    if mode == "random":
        for _ in range(n):
            x0 = _rand_int(rng, 0, max_x)
            y0 = _rand_int(rng, 0, max_y)
            boxes.append((x0, y0, x0 + size, y0 + size))
    else:
        n_cand = min(max(n, 4 * n), max_candidates)
        # Convert before expanding to float to avoid three full-size float channels.
        gray = None
        if w*h <= 4_000_000:
            gray = np.array(work_img.convert("L"), dtype=np.float32)
            gray /= 255.0

        # Always include center plus random candidates up to hard cap n_cand.
        cands: list[tuple[int, int]] = [(max_x // 2, max_y // 2)]
        while len(cands) < n_cand:
            cands.append((_rand_int(rng, 0, max_x), _rand_int(rng, 0, max_y)))

        cands = list(dict.fromkeys(cands))
        if len(cands) < n:
            used = set(cands)
            for i in range(min(n, (max_x+1)*(max_y+1))):
                point = (i % (max_x+1), i // (max_x+1))
                if point not in used:
                    cands.append(point)
                if len(cands) >= n:
                    break
        scored: list[tuple[float, int, int]] = []
        for x0, y0 in cands:
            if gray is None:
                region=work_img.crop((x0,y0,x0+size,y0+size))
                patch=np.asarray(region.convert("L"),dtype=np.float32)/255.
                e=_local_gradient_energy(patch,0,0,size=size)
            else:
                e = _local_gradient_energy(gray, x0, y0, size=size)
            scored.append((e, x0, y0))
        scored.sort(key=lambda t: t[0], reverse=True)

        # Select top n with light spatial spacing (min_dist >= size // 2 when possible).
        min_dist_sq = (size // 2) ** 2
        chosen: list[tuple[int, int]] = []
        deferred: list[tuple[int, int]] = []
        for _, x0, y0 in scored:
            if len(chosen) >= n:
                break
            too_close = any((x0 - cx) ** 2 + (y0 - cy) ** 2 < min_dist_sq for cx, cy in chosen)
            if not too_close:
                chosen.append((x0, y0))
            else:
                deferred.append((x0, y0))
        while len(chosen) < n and deferred:
            chosen.append(deferred.pop(0))
        while len(chosen) < n:
            chosen.append((scored[0][1], scored[0][2]))

        boxes = [(x0, y0, x0 + size, y0 + size) for x0, y0 in chosen]

    crops = [work_img.crop(box) for box in boxes]
    if return_boxes:
        return crops, boxes
    return crops


def resize_whole(
    img: Image.Image,
    size: int = 64,
    rng: RNGType = None,
    train: bool = False,
) -> Image.Image:
    """Secondary whole-image resize baseline path (comparison against native_crops).

    - train=False: deterministic center square crop + BICUBIC resize to (size, size).
    - train=True: square crop -> intermediate resize with random resampler ->
                  final resize to (size, size) with random resampler from
                  {BOX, BILINEAR, BICUBIC, LANCZOS}.
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    side = min(w, h)

    if not train:
        left = (w - side) // 2
        top = (h - side) // 2
        cropped = rgb.crop((left, top, left + side, top + side))
        if cropped.size != (size, size):
            cropped = cropped.resize((size, size), resample=Image.Resampling.BICUBIC)
        return cropped

    max_left = max(0, w - side)
    max_top = max(0, h - side)
    left = _rand_int(rng, 0, max_left)
    top = _rand_int(rng, 0, max_top)
    cropped = rgb.crop((left, top, left + side, top + side))

    max_mid = max(size, min(side, size * 4))
    mid = _rand_int(rng, size, max_mid)
    res_mid = _rand_choice(rng, RESAMPLERS)
    res_final = _rand_choice(rng, RESAMPLERS)
    if cropped.size != (mid, mid):
        cropped = cropped.resize((mid, mid), resample=res_mid)
    if cropped.size != (size, size):
        cropped = cropped.resize((size, size), resample=res_final)
    return cropped


def to_tensor64(img_or_arr: Image.Image | np.ndarray | torch.Tensor, size: int = 64) -> torch.Tensor:
    """Convert an image, HWC/CHW numpy array, or tensor into float32 [0, 1] (3, size, size)."""
    if isinstance(img_or_arr, torch.Tensor):
        t = img_or_arr.detach().to(dtype=torch.float32)
        if t.ndim != 3:
            raise ValueError(f"Expected 3D tensor (C, H, W), got shape {tuple(t.shape)}")
        if t.shape[1:] != (size, size):
            raise ValueError(f"Expected spatial shape ({size}, {size}), got {tuple(t.shape[1:])}")
        if t.max().item() > 1.0:
            t = t / 255.0
        return t.clamp(0.0, 1.0).contiguous()

    if isinstance(img_or_arr, Image.Image):
        rgb = img_or_arr.convert("RGB")
        if rgb.size != (size, size):
            raise ValueError(f"Expected PIL image size ({size}, {size}), got {rgb.size}")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    arr_np = np.asarray(img_or_arr)
    if arr_np.ndim != 3 or arr_np.shape != (size, size, 3):
        raise ValueError(f"Expected HWC numpy array ({size}, {size}, 3), got {arr_np.shape}")
    if arr_np.dtype == np.uint8:
        arr_f = arr_np.astype(np.float32) / 255.0
    else:
        arr_f = arr_np.astype(np.float32)
        if arr_f.max() > 1.0:
            arr_f = arr_f / 255.0
    return torch.from_numpy(np.clip(arr_f, 0.0, 1.0)).permute(2, 0, 1).contiguous()


def to_64(
    img: Image.Image,
    rng: RNGType = None,
    size: int = 64,
    crop_mode: str = "native",
    train: bool = True,
    apply_reencode: bool | None = None,
    apply_degrade: bool | None = None,
) -> torch.Tensor:
    """Unified single-crop 64x64 pipeline (always label-independent)."""
    use_reenc = train if apply_reencode is None else apply_reencode
    use_deg = train if apply_degrade is None else apply_degrade

    work = reencode_stage(img, rng=rng) if use_reenc else img.convert("RGB")
    if crop_mode == "native":
        patch = native_crops(
            work,
            n=1,
            size=size,
            rng=rng,
            mode="random" if train else "texture",
        )[0]
    elif crop_mode == "resize":
        patch = resize_whole(work, size=size, rng=rng, train=train)
    else:
        raise ValueError(f"Unknown crop_mode '{crop_mode}'")

    t = to_tensor64(patch, size=size)
    if use_deg:
        t = degrade_stage(t, rng=rng)
    return t


def apply_bandlimit_batch(
    x: torch.Tensor,
    p: float = 0.5,
    r_min: float = 16.0,
    r_max: float = 32.0,
) -> torch.Tensor:
    """Apply random low-pass band-limit to `p` fraction of batch samples (training loop only).

    Replaces selected images with Re(ifft2c(fft2c(x) * M_low(r))).clamp(0, 1)
    where r ~ Uniform[r_min, r_max], identically for real and fake classes.
    """
    if p <= 0.0 or x.shape[0] == 0:
        return x
    b, _, h, w = x.shape
    apply_mask = torch.rand(b, device=x.device) < float(p)
    n_apply = int(apply_mask.sum().item())
    if n_apply == 0:
        return x
    radii = torch.empty(n_apply, device=x.device, dtype=torch.float32).uniform_(float(r_min), float(r_max))
    lp_masks = low_pass_mask(h, w, radii, device=x.device, dtype=torch.float32)
    out = x.clone()
    filtered = filter_image(x[apply_mask], lp_masks).clamp(0.0, 1.0).to(dtype=x.dtype)
    out[apply_mask] = filtered
    return out
