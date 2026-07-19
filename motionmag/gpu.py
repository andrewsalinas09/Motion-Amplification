"""Optional CUDA (PyTorch) acceleration path.

Drop-in GPU versions of decompose() and magnify_luma() that produce output
numerically matching the canonical NumPy path (within ~1e-4). The NumPy path in
pyramid.py / riesz.py / magnify.py stays authoritative; this module just runs the
same math as batched conv2d over frames on the GPU.

Why it is much faster: every spatial operation (pyramid build/collapse, Riesz
transform, amplitude-weighted blur) is a small-kernel convolution, and the whole
clip is one big batch. The temporal phase differences are computed for all frames
at once and accumulated with a cumsum instead of a per-frame Python loop.

Boundary handling is matched to the NumPy path exactly:
  - pyramid build/collapse use numpy.pad 'reflect' (no edge repeat) -> torch 'reflect'
  - Riesz + Gaussian use scipy.ndimage 'reflect' (edge repeated)   -> manual symmetric pad
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    _HAVE_TORCH = True
except Exception:  # noqa: BLE001
    _HAVE_TORCH = False

from .config import MagnifyConfig
from .magnify import Decomposition
from .pyramid import bL, bH, T as _MCC_NP, directL, directH, pyramid_shapes
from .riesz import KERNEL_X, KERNEL_Y
from .temporal import temporal_bandpass, design_fir_bandpass

_EPS = 1e-9


def is_available() -> bool:
    return _HAVE_TORCH and torch.cuda.is_available()


def _device():
    return torch.device("cuda" if is_available() else "cpu")


# --- kernels (flipped so conv2d's correlation == numpy convolution) ----------- #
def _kernel(np_kernel):
    k = np.ascontiguousarray(np_kernel[::-1, ::-1]).astype(np.float32)
    return torch.from_numpy(k)[None, None]  # (1,1,kh,kw)


def _prep(dev):
    g = {}
    g["mcc"] = _kernel(_MCC_NP).to(dev)
    g["kx"] = _kernel(KERNEL_X).to(dev)
    g["ky"] = _kernel(KERNEL_Y).to(dev)
    g["dL2"] = _kernel(directL * 2.0).to(dev)
    g["dH"] = _kernel(directH).to(dev)
    g["bL2"] = (bL * 2.0).astype(np.float32)
    g["bH"] = bH.astype(np.float32)
    return g


# --- padding modes ------------------------------------------------------------ #
def _pad_reflect(x, p):
    """numpy.pad 'reflect' (no edge repeat) -- pyramid build/collapse boundary."""
    return F.pad(x, (p, p, p, p), mode="reflect")


def _pad_sym(x, p):
    """scipy.ndimage 'reflect' (edge repeated) == numpy 'symmetric'."""
    left = x[..., :p].flip(-1)
    right = x[..., -p:].flip(-1)
    x = torch.cat([left, x, right], dim=-1)
    top = x[..., :p, :].flip(-2)
    bot = x[..., -p:, :].flip(-2)
    return torch.cat([top, x, bot], dim=-2)


def _conv_reflect(x, k, p):
    return F.conv2d(_pad_reflect(x, p), k)


def _conv_sym(x, k, p):
    return F.conv2d(_pad_sym(x, p), k)


# --- pyramid build (matches build_pyramid) ------------------------------------ #
def _build_level(im, g):
    """im: (T,1,h,w) -> (hipass band, decimated lowpass)."""
    bL2, bH_ = g["bL2"], g["bH"]
    y = im
    lop = bL2[0] * im
    hip = bH_[0] * im
    for k in range(1, bL2.size):
        y = _conv_reflect(y, g["mcc"], 1)
        lop = lop + float(bL2[k]) * y
        hip = hip + float(bH_[k]) * y
    return hip, lop[:, :, 0::2, 0::2]


def _riesz(band, g):
    return _conv_sym(band, g["kx"], 1), _conv_sym(band, g["ky"], 1)


def _frames_per_chunk(bytes_per_frame: float, free_frac: float = 0.35) -> int:
    """Frames per GPU chunk that fit within a fraction of free VRAM."""
    if not is_available():
        return 1_000_000
    free, _ = torch.cuda.mem_get_info()
    return max(4, int((free * free_frac) // max(bytes_per_frame, 1)))


def _phase_diff_gpu(cb, cx, cy, pb, px, py):
    """Per-frame quaternionic phase difference (cos/sin), atan2 form, float32."""
    q_real = cb * pb + cx * px + cy * py
    q_x = -cb * px + pb * cx
    q_y = -cb * py + pb * cy
    orient_mag = torch.sqrt(q_x * q_x + q_y * q_y)
    phase_diff = torch.atan2(orient_mag, q_real)
    onorm = orient_mag + _EPS
    return phase_diff * q_x / onorm, phase_diff * q_y / onorm


def decompose_gpu(luma: np.ndarray, fps: float, min_size: int = 16,
                  progress=None) -> Decomposition:
    """GPU decomposition; returns a standard (CPU-backed) Decomposition.

    Build + Riesz + phase accumulation all run on the GPU in one pass over
    frame-chunks. A running phase accumulator and the previous frame's
    coefficients are carried across chunk boundaries, so VRAM stays bounded at
    any resolution while the phase work still benefits from the GPU.
    """
    dev = _device()
    g = _prep(dev)
    luma = np.asarray(luma, dtype=np.float32)
    T, H, W = luma.shape
    shapes = pyramid_shapes((H, W), min_size=min_size)
    n_bands = len(shapes) - 1

    band = [np.empty((T, *shapes[k]), np.float32) for k in range(n_bands)]
    rx = [np.empty((T, *shapes[k]), np.float32) for k in range(n_bands)]
    ry = [np.empty((T, *shapes[k]), np.float32) for k in range(n_bands)]
    pcos = [np.empty((T, *shapes[k]), np.float32) for k in range(n_bands)]
    psin = [np.empty((T, *shapes[k]), np.float32) for k in range(n_bands)]
    residual = np.empty((T, *shapes[-1]), np.float32)

    prev_b = [None] * n_bands   # last frame of previous chunk (GPU, small)
    prev_r1 = [None] * n_bands
    prev_r2 = [None] * n_bands
    acc_c = [None] * n_bands     # running accumulated phase (GPU, [1,1,h,w])
    acc_s = [None] * n_bands

    per_frame = H * W * 4 * 24   # input + McClellan iterates + Riesz + phase temporaries
    cs = _frames_per_chunk(per_frame)
    for s in range(0, T, cs):
        e = min(s + cs, T)
        cur = torch.from_numpy(luma[s:e]).to(dev)[:, None]  # (n,1,H,W)
        for k in range(n_bands):
            hip, lop = _build_level(cur, g)
            r1, r2 = _riesz(hip, g)
            band[k][s:e] = hip[:, 0].cpu().numpy()
            rx[k][s:e] = r1[:, 0].cpu().numpy()
            ry[k][s:e] = r2[:, 0].cpu().numpy()

            # Prepend the carried previous frame (or self, for the very first
            # frame -> zero diff) so every chunk yields one diff per frame.
            if prev_b[k] is None:
                pb, pr1, pr2 = hip[:1], r1[:1], r2[:1]
                ac = torch.zeros_like(hip[:1])
                as_ = torch.zeros_like(hip[:1])
            else:
                pb, pr1, pr2, ac, as_ = prev_b[k], prev_r1[k], prev_r2[k], acc_c[k], acc_s[k]
            fb = torch.cat([pb, hip], 0)
            f1 = torch.cat([pr1, r1], 0)
            f2 = torch.cat([pr2, r2], 0)
            dcos, dsin = _phase_diff_gpu(fb[1:], f1[1:], f2[1:], fb[:-1], f1[:-1], f2[:-1])
            pc = ac + torch.cumsum(dcos, dim=0)
            ps = as_ + torch.cumsum(dsin, dim=0)
            pcos[k][s:e] = pc[:, 0].cpu().numpy()
            psin[k][s:e] = ps[:, 0].cpu().numpy()

            acc_c[k], acc_s[k] = pc[-1:].clone(), ps[-1:].clone()
            prev_b[k], prev_r1[k], prev_r2[k] = hip[-1:].clone(), r1[-1:].clone(), r2[-1:].clone()
            del hip, r1, r2, fb, f1, f2, dcos, dsin, pc, ps
            cur = lop
        residual[s:e] = cur[:, 0].cpu().numpy()
        del cur
        if is_available():
            torch.cuda.empty_cache()
        if progress is not None:
            progress(e, T)

    return Decomposition(fps=fps, min_size=min_size, n_frames=T, level_shapes=shapes,
                         band=band, riesz_x=rx, riesz_y=ry,
                         phase_cos=pcos, phase_sin=psin, residual=residual)


# --- magnify ------------------------------------------------------------------ #
def _gaussian1d(sigma, dev):
    radius = int(4.0 * sigma + 0.5)  # scipy gaussian_filter default truncate=4.0
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    w = np.exp(-0.5 * (x / sigma) ** 2)
    w /= w.sum()
    return torch.tensor(w, dtype=torch.float32, device=dev), radius


def _pad_axis(x, p, dim):
    if dim == -1:
        return torch.cat([x[..., :p].flip(-1), x, x[..., -p:].flip(-1)], dim=-1)
    return torch.cat([x[..., :p, :].flip(-2), x, x[..., -p:, :].flip(-2)], dim=-2)


def _gblur(x, w, r):
    """Separable Gaussian over spatial axes, symmetric (ndimage-'reflect') pad."""
    kh = w.view(1, 1, -1, 1)
    kw = w.view(1, 1, 1, -1)
    x = F.conv2d(_pad_axis(x, r, dim=-2), kh)   # blur rows
    x = F.conv2d(_pad_axis(x, r, dim=-1), kw)   # blur cols
    return x


def _odd_ext_t(x, n):
    """Odd (antisymmetric) extension along time -- matches scipy filtfilt padtype."""
    left = 2 * x[:1] - torch.flip(x[1:n + 1], [0])
    right = 2 * x[-1:] - torch.flip(x[-(n + 1):-1], [0])
    return torch.cat([left, x, right], 0)


def _fir_zero_phase(x, taps, dev):
    """Zero-phase FIR (forward-backward) along time on (T,h,w), matching filtfilt.

    Symmetric firwin taps -> forward then backward causal convolution == the
    filtfilt used on the CPU. Odd extension of length padlen then trim.
    """
    T, h, w = x.shape
    ntaps = taps.size
    edge = min(3 * (ntaps - 1), T - 1)
    xe = _odd_ext_t(x, edge)
    L = xe.shape[0]
    seq = xe.permute(1, 2, 0).reshape(-1, 1, L)         # (h*w, 1, L)
    kb = torch.from_numpy(taps.astype(np.float32)).to(dev).view(1, 1, -1)
    fwd = F.conv1d(F.pad(seq, (ntaps - 1, 0)), kb)
    bwd = F.conv1d(F.pad(fwd.flip(-1), (ntaps - 1, 0)), kb).flip(-1)
    return bwd[..., edge:edge + T].reshape(h, w, T).permute(2, 0, 1)


def _fir_filter_band(phase_np, taps, dev):
    """GPU zero-phase FIR band-pass of a whole band (T,h,w), row-chunked for VRAM.

    Removes the temporal mean first (as temporal_bandpass does) so DC never leaks.
    """
    T, h, w = phase_np.shape
    out = np.empty_like(phase_np)
    per_row = T * w * 4 * 10  # phase + odd-ext + conv temporaries per image row
    rows = min(h, max(1, _frames_per_chunk(per_row)))
    for r in range(0, h, rows):
        blk = torch.from_numpy(phase_np[:, r:r + rows, :]).to(dev)
        blk = blk - blk.mean(0, keepdim=True)
        out[:, r:r + rows, :] = _fir_zero_phase(blk, taps, dev).cpu().numpy()
        del blk
        if is_available():
            torch.cuda.empty_cache()
    return out


def _phase_shift(band, r1, r2, pc, ps):
    mag = torch.sqrt(pc * pc + ps * ps)
    sinc = torch.where(mag > _EPS, torch.sin(mag) / (mag + _EPS), torch.zeros_like(mag))
    exp_real = torch.cos(mag)
    return exp_real * band - (pc * sinc) * r1 - (ps * sinc) * r2


def magnify_luma_gpu(decomp: Decomposition, cfg: MagnifyConfig, progress=None) -> np.ndarray:
    """GPU magnify. Temporal filtering runs on the CPU (exact scipy match); the
    blur + phase-shift + collapse run on the GPU in frame-chunks so VRAM use is
    bounded regardless of resolution/clip length.
    """
    dev = _device()
    g = _prep(dev)
    fps = cfg.fps or decomp.fps
    T = decomp.n_frames
    sig = cfg.sigma_spatial
    skip_finest = cfg.attenuate_residual_highpass
    n_proc = decomp.n_bands - (1 if skip_finest else 0)

    # 1. Temporal band-pass per processed band. FIR runs on the GPU (its long
    #    convolution is the bottleneck); IIR is recursive so it stays on the CPU
    #    (it is cheap there anyway).
    fcos, fsin = {}, {}
    step = 0
    total = n_proc + 1  # fixed up once the chunk count is known

    def tick():
        nonlocal step
        step += 1
        if progress is not None:
            progress(min(step, total), total)

    use_gpu_fir = cfg.temporal_filter == "fir"
    taps = (design_fir_bandpass(cfg.f_lo, cfg.f_hi, fps, order=cfg.fir_order, n_frames=T)
            if use_gpu_fir else None)
    for k in range(decomp.n_bands):
        if skip_finest and k == 0:
            continue
        if use_gpu_fir:
            fcos[k] = _fir_filter_band(decomp.phase_cos[k], taps, dev)
            fsin[k] = _fir_filter_band(decomp.phase_sin[k], taps, dev)
        else:
            fcos[k] = temporal_bandpass(decomp.phase_cos[k], cfg.f_lo, cfg.f_hi, fps,
                                        mode=cfg.temporal_filter, order=cfg.fir_order)
            fsin[k] = temporal_bandpass(decomp.phase_sin[k], cfg.f_lo, cfg.f_hi, fps,
                                        mode=cfg.temporal_filter, order=cfg.fir_order)
        tick()

    if sig > 0:
        gw, gr = _gaussian1d(sig, dev)

    # 2. Blur + phase-shift + collapse per frame-chunk (bounds VRAM).
    H, W = decomp.level_shapes[0]
    luma_out = np.empty((T, H, W), np.float32)
    per_frame = sum(h * w for (h, w) in decomp.level_shapes) * 4 * 12
    cs = _frames_per_chunk(per_frame)
    n_chunks = (T + cs - 1) // cs
    total = n_proc + n_chunks  # correct the progress denominator now that cs is known

    for s in range(0, T, cs):
        e = min(s + cs, T)
        mag_bands = [None] * decomp.n_bands
        for k in range(decomp.n_bands):
            b = torch.from_numpy(decomp.band[k][s:e]).to(dev)[:, None]
            if skip_finest and k == 0:
                mag_bands[k] = b
                continue
            r1 = torch.from_numpy(decomp.riesz_x[k][s:e]).to(dev)[:, None]
            r2 = torch.from_numpy(decomp.riesz_y[k][s:e]).to(dev)[:, None]
            fc = torch.from_numpy(fcos[k][s:e]).to(dev)[:, None]
            fs = torch.from_numpy(fsin[k][s:e]).to(dev)[:, None]
            if sig > 0:
                amp = torch.sqrt(b * b + r1 * r1 + r2 * r2)
                den = _gblur(amp, gw, gr) + _EPS
                fc = _gblur(fc * amp, gw, gr) / den
                fs = _gblur(fs * amp, gw, gr) / den
                del amp, den
            mag_bands[k] = _phase_shift(b, r1, r2, cfg.alpha * fc, cfg.alpha * fs)
            del b, r1, r2, fc, fs

        lo = torch.from_numpy(decomp.residual[s:e]).to(dev)[:, None]
        for k in range(decomp.n_bands - 1, -1, -1):
            band = mag_bands[k]
            n, _, h, w = band.shape
            up = torch.zeros((n, 1, h, w), device=dev)
            up[:, :, 0::2, 0::2] = lo
            lo = F.conv2d(_pad_reflect(up, 4), g["dL2"]) + F.conv2d(_pad_reflect(band, 4), g["dH"])
            mag_bands[k] = None
            del band, up
        luma_out[s:e] = lo[:, 0].cpu().numpy()
        del lo, mag_bands
        if is_available():
            torch.cuda.empty_cache()
        tick()

    return luma_out
