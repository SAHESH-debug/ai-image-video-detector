"""2D centered DFT utilities, radial frequency masks, and circular filtering.

Linear Algebra-4 connection:
The 2D unnormalized DFT on an H x W image X is the separable Kronecker
product transformation vec(F(X)) = (F_W kron F_H) vec(X) = vec(F_H X F_W),
and pointwise multiplication in frequency domain (F(X) * M) corresponds to
multiplication by a doubly block-circulant matrix (2D circular convolution
with the spatial kernel h = Re(idft2(ifftshift(M)))).
"""

from __future__ import annotations

import math

import torch

_DFT_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _canonical_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def dft_matrix(n: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Build and cache the N x N 1D complex DFT matrix in float32/complex64.

    Formula:
        F[k, n] = exp(-2 * pi * i * ((k * n) % N) / N)
    where (k * n) % N is reduced in integer arithmetic before applying cos/sin.
    """
    if n <= 0:
        raise ValueError(f"DFT size must be positive, got {n}")
    dev = _canonical_device(device)
    key = (int(n), str(dev))
    cached = _DFT_CACHE.get(key)
    if cached is not None:
        return cached

    with torch.autocast(device_type=dev.type, enabled=False):
        with torch.no_grad():
            k = torch.arange(n, device=dev, dtype=torch.int64).unsqueeze(1)
            col = torch.arange(n, device=dev, dtype=torch.int64).unsqueeze(0)
            phase_idx = (k * col) % int(n)
            angles = (-2.0 * math.pi / float(n)) * phase_idx.to(torch.float32)
            mat = torch.complex(torch.cos(angles), torch.sin(angles)).contiguous()
    # Large, variable-resolution inputs should not accumulate permanent GPU buffers.
    if n <= 512:
        if len(_DFT_CACHE) >= 16:
            _DFT_CACHE.pop(next(iter(_DFT_CACHE)))
        _DFT_CACHE[key] = mat
    return mat


def dft2(x: torch.Tensor) -> torch.Tensor:
    """Compute uncentered 2D DFT over the last two dimensions via DFT matrix multiplication.

    Formula:
        F[k, n] = exp(-2 * pi * i * ((k * n) % N) / N)
        dft2(x) = F_H @ x @ F_W   (using symmetry F_W^T = F_W)

    Computed in float32 / complex64 outside torch.autocast (complex bfloat16 is unsupported).
    """
    h, w = x.shape[-2], x.shape[-1]
    dev = _canonical_device(x.device)
    with torch.autocast(device_type=dev.type, enabled=False):
        if x.is_complex():
            x_c = x.to(torch.complex64)
        else:
            x_f = x.float()
            x_c = torch.complex(x_f, torch.zeros_like(x_f))
        f_h = dft_matrix(h, device=dev)
        f_w = dft_matrix(w, device=dev)
        return torch.matmul(torch.matmul(f_h, x_c), f_w)


def idft2(X: torch.Tensor) -> torch.Tensor:
    """Compute uncentered inverse 2D DFT over the last two dimensions via conjugate DFT matrices.

    Formula:
        idft2(X) = conj(F_H) @ X @ conj(F_W) / (H * W)

    Computed in float32 / complex64 outside torch.autocast.
    """
    h, w = X.shape[-2], X.shape[-1]
    dev = _canonical_device(X.device)
    with torch.autocast(device_type=dev.type, enabled=False):
        if X.is_complex():
            X_c = X.to(torch.complex64)
        else:
            X_f = X.float()
            X_c = torch.complex(X_f, torch.zeros_like(X_f))
        f_h_conj = dft_matrix(h, device=dev).conj()
        f_w_conj = dft_matrix(w, device=dev).conj()
        return torch.matmul(torch.matmul(f_h_conj, X_c), f_w_conj) / float(h * w)


def fftshift_manual(x: torch.Tensor, dims: tuple[int, ...] | int = (-2, -1)) -> torch.Tensor:
    """Shift zero-frequency bin to the center of each specified axis via torch.roll.

    Formula:
        fftshift(x, axis=d) = torch.roll(x, shifts=N_d // 2, dims=d)
    """
    if isinstance(dims, int):
        dims = (dims,)
    shifts = tuple(x.shape[d] // 2 for d in dims)
    return torch.roll(x, shifts=shifts, dims=dims)


def ifftshift_manual(x: torch.Tensor, dims: tuple[int, ...] | int = (-2, -1)) -> torch.Tensor:
    """Undo fftshift_manual along each specified axis via torch.roll.

    Formula:
        ifftshift(X, axis=d) = torch.roll(X, shifts=-(N_d // 2), dims=d)
    """
    if isinstance(dims, int):
        dims = (dims,)
    shifts = tuple(-(x.shape[d] // 2) for d in dims)
    return torch.roll(x, shifts=shifts, dims=dims)


def _fft1d_radix2(x_c: torch.Tensor) -> torch.Tensor:
    n = x_c.shape[-1]
    if n == 1:
        return x_c
    even = _fft1d_radix2(x_c[..., 0::2])
    odd = _fft1d_radix2(x_c[..., 1::2])
    half = n // 2
    k = torch.arange(half, device=x_c.device, dtype=torch.float32)
    angles = (-2.0 * math.pi / float(n)) * k
    twiddle = torch.complex(torch.cos(angles), torch.sin(angles))
    t = odd * twiddle
    return torch.cat([even + t, even - t], dim=-1)


def fft1d(x: torch.Tensor) -> torch.Tensor:
    """Recursive radix-2 Cooley-Tukey 1D DFT along the last dimension (N must be a power of 2).

    Formula:
        X[k]       = E[k] + exp(-2*pi*i*k/N) * O[k]
        X[k + N/2] = E[k] - exp(-2*pi*i*k/N) * O[k],   k = 0 .. N/2 - 1
    where E = fft1d(x[..., 0::2]) and O = fft1d(x[..., 1::2]).
    """
    n = x.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Cooley-Tukey fft1d requires a power-of-2 length, got N={n}")
    dev = _canonical_device(x.device)
    with torch.autocast(device_type=dev.type, enabled=False):
        if x.is_complex():
            x_c = x.to(torch.complex64)
        else:
            x_f = x.float()
            x_c = torch.complex(x_f, torch.zeros_like(x_f))
        return _fft1d_radix2(x_c)


def fft2_manual(x: torch.Tensor) -> torch.Tensor:
    """Uncentered 2D DFT via recursive radix-2 Cooley-Tukey `fft1d` along rows then columns.

    Formula:
        fft2_manual(x) = fft1d_cols(fft1d_rows(x))
    Computed in float32 / complex64 outside torch.autocast; H and W must be powers of 2.
    """
    dev = _canonical_device(x.device)
    with torch.autocast(device_type=dev.type, enabled=False):
        row_fft = fft1d(x)
        return fft1d(row_fft.transpose(-2, -1)).transpose(-2, -1)


def fft2c(x: torch.Tensor) -> torch.Tensor:
    """Compute the centered 2D DFT per channel over the last two spatial dimensions.

    Formula:
        X_c[u, v] = fftshift_manual( F_H @ x @ F_W )
    Computed in float32 / complex64 outside torch.autocast using the cached DFT matrices.
    """
    return fftshift_manual(dft2(x), dims=(-2, -1))


def ifft2c(X: torch.Tensor) -> torch.Tensor:
    """Compute the inverse centered 2D DFT over the last two dimensions.

    Formula:
        I[y, x] = (1 / (H W)) * conj(F_H) @ ifftshift_manual(X_c) @ conj(F_W)
    Computed in float32 / complex64 outside torch.autocast.
    """
    return idft2(ifftshift_manual(X, dims=(-2, -1)))


def radial_distance(
    h: int,
    w: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute Euclidean distance of each centered frequency bin from DC (h // 2, w // 2).

    Formula:
        D[u, v] = sqrt((u - floor(H / 2))^2 + (v - floor(W / 2))^2)
    For 32x32, Nyquist is at radius 16 and corners reach sqrt(16^2 + 16^2) ~= 22.63.
    """
    ky = torch.arange(h, device=device, dtype=dtype) - (h // 2)
    kx = torch.arange(w, device=device, dtype=dtype) - (w // 2)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    return torch.sqrt(yy * yy + xx * xx)


def low_pass_mask(
    h: int,
    w: int,
    r: float | torch.Tensor,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create a binary circular low-pass mask M_low in {0, 1}^{H x W} (or [B, 1, H, W]).

    Formula:
        M_low[u, v] = 1 if D[u, v] <= r else 0
    If `r` is a 1D tensor of shape (B,), returns shape (B, 1, H, W).
    """
    dist = radial_distance(h, w, device=device, dtype=dtype)
    if isinstance(r, torch.Tensor):
        r_view = r.to(device=device, dtype=dtype).view(-1, 1, 1, 1)
        return (dist.view(1, 1, h, w) <= r_view).to(dtype)
    return (dist <= float(r)).to(dtype)


def high_pass_mask(
    h: int,
    w: int,
    r: float | torch.Tensor,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create the complementary circular high-pass mask M_high.

    Formula:
        M_high[u, v] = 1 - M_low[u, v]
    """
    return 1.0 - low_pass_mask(h, w, r, device=device, dtype=dtype)


def filter_image(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Filter image(s) in the centered 2D DFT domain without clipping pixel bounds.

    Formula:
        x_filt = Re( ifft2c( fft2c(x) * mask ) )
    Note: Filtered images can naturally leave [0, 1] and are NOT clipped.
    """
    dev = _canonical_device(x.device)
    with torch.autocast(device_type=dev.type, enabled=False):
        spectrum = fft2c(x)
        mask_cast = mask.to(device=spectrum.device, dtype=spectrum.real.dtype)
        filtered = ifft2c(spectrum * mask_cast).real
    return filtered


def log_magnitude_spectrum(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute log-magnitude spectrum for visualization.

    Formula:
        S[u, v] = log(1 + |fft2c(x)[u, v]| + eps)
    """
    dev = _canonical_device(x.device)
    with torch.autocast(device_type=dev.type, enabled=False):
        return torch.log1p(torch.abs(fft2c(x)) + eps)


def gaussian_blur_dft(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply separable 2D Gaussian blur in the frequency domain via `dft2` and `idft2`.

    Formula:
        d_N[n] = min(n, N - n)                              (circular distance from 0)
        g_N[n] = exp(-d_N[n]^2 / (2 * sigma^2)), normalized to sum = 1
        K[y, x] = g_H[y] * g_W[x]                           (separable 2D kernel)
        x_blur  = clamp(Re(idft2(dft2(x) * dft2(K))), 0, 1)
    """
    if sigma <= 0.0:
        return x
    h, w = x.shape[-2], x.shape[-1]
    dev = _canonical_device(x.device)
    with torch.autocast(device_type=dev.type, enabled=False):
        dy = torch.arange(h, device=dev, dtype=torch.float32)
        dy = torch.minimum(dy, float(h) - dy)
        gy = torch.exp(-0.5 * (dy / float(sigma)) ** 2)
        gy = gy / gy.sum()

        dx = torch.arange(w, device=dev, dtype=torch.float32)
        dx = torch.minimum(dx, float(w) - dx)
        gx = torch.exp(-0.5 * (dx / float(sigma)) ** 2)
        gx = gx / gx.sum()

        kernel_2d = torch.outer(gy, gx)
        spec_x = dft2(x)
        spec_k = dft2(kernel_2d)
        return idft2(spec_x * spec_k).real.clamp(0.0, 1.0)
