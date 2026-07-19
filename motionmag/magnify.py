"""Top-level pipeline: decompose a clip into per-level phase signals, then
temporally filter + amplitude-weight + phase-shift + collapse to magnify.

The Decomposition is the expensive, reusable artifact -- it holds the per-pixel
phase time series that both the spectrum probe and the magnifier consume. Build
it once; changing the temporal band only re-runs filtering + collapse.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from .config import MagnifyConfig
from .pyramid import build_pyramid, collapse_pyramid, pyramid_shapes, directL, directH
from .riesz import (
    riesz_transform, phase_difference_and_amplitude, phase_shift_real_part,
    amplitude_weighted_blur, gaussian_kernel,
)
from .temporal import temporal_bandpass


@dataclass
class Decomposition:
    """Full-clip Riesz decomposition held in RAM.

    Per band level k (0 = finest/highest-freq), each list entry is a [T, h, w]
    float32 array. `residual` is the low-pass residual per frame. `phase_cos` /
    `phase_sin` are the temporally *accumulated* quaternionic phase (phi*cos t,
    phi*sin t) relative to frame 0 -- i.e. already unwrapped by accumulation.
    """
    fps: float
    min_size: int
    n_frames: int
    level_shapes: list[tuple[int, int]]
    band: list[np.ndarray]        # I  (the band level itself)
    riesz_x: list[np.ndarray]     # R1
    riesz_y: list[np.ndarray]     # R2
    phase_cos: list[np.ndarray]   # accumulated phi*cos(theta)
    phase_sin: list[np.ndarray]   # accumulated phi*sin(theta)
    residual: np.ndarray          # [T, hr, wr]

    @property
    def n_bands(self) -> int:
        return len(self.band)

    def amplitude(self, k: int, t: int) -> np.ndarray:
        """Per-frame monogenic amplitude sqrt(I^2 + R1^2 + R2^2) at level k, frame t."""
        return np.sqrt(self.band[k][t] ** 2 + self.riesz_x[k][t] ** 2 + self.riesz_y[k][t] ** 2)


def decompose(luma: np.ndarray, fps: float, min_size: int = 16,
              progress=None) -> Decomposition:
    """Build the Riesz pyramid of every frame and accumulate phase over time.

    luma: (T, H, W) float32 in [0, 1].
    """
    luma = np.asarray(luma, dtype=np.float32)
    T = luma.shape[0]
    shapes = pyramid_shapes(luma.shape[1:], min_size=min_size)
    n_bands = len(shapes) - 1

    band = [np.empty((T, *shapes[k]), np.float32) for k in range(n_bands)]
    rx = [np.empty((T, *shapes[k]), np.float32) for k in range(n_bands)]
    ry = [np.empty((T, *shapes[k]), np.float32) for k in range(n_bands)]
    pcos = [np.zeros((T, *shapes[k]), np.float32) for k in range(n_bands)]
    psin = [np.zeros((T, *shapes[k]), np.float32) for k in range(n_bands)]
    residual = np.empty((T, *shapes[-1]), np.float32)

    prev_I: list[np.ndarray] = [None] * n_bands
    prev_R1: list[np.ndarray] = [None] * n_bands
    prev_R2: list[np.ndarray] = [None] * n_bands

    for t in range(T):
        levels = build_pyramid(luma[t], min_size=min_size)
        residual[t] = levels[-1]
        for k in range(n_bands):
            I = levels[k].astype(np.float32)
            R1, R2 = riesz_transform(I)
            band[k][t] = I
            rx[k][t] = R1
            ry[k][t] = R2
            if t > 0:
                dcos, dsin, _ = phase_difference_and_amplitude(
                    I, R1, R2, prev_I[k], prev_R1[k], prev_R2[k])
                pcos[k][t] = pcos[k][t - 1] + dcos
                psin[k][t] = psin[k][t - 1] + dsin
            prev_I[k], prev_R1[k], prev_R2[k] = I, R1, R2
        if progress is not None:
            progress(t + 1, T)

    return Decomposition(fps=fps, min_size=min_size, n_frames=T, level_shapes=shapes,
                         band=band, riesz_x=rx, riesz_y=ry,
                         phase_cos=pcos, phase_sin=psin, residual=residual)


def magnify_luma(decomp: Decomposition, cfg: MagnifyConfig, progress=None) -> np.ndarray:
    """Produce the magnified luminance clip (T, H, W) float32 from a Decomposition.

    Progress spans the whole operation (per-band phase-shift + collapse), so the
    caller's bar moves the entire time rather than sitting at 0% during the
    (dominant) per-band work and only advancing during the final collapse.
    """
    fps = cfg.fps or decomp.fps
    T = decomp.n_frames
    kernel = gaussian_kernel(cfg.sigma_spatial) if cfg.sigma_spatial > 0 else None

    skip_finest = cfg.attenuate_residual_highpass
    n_proc = decomp.n_bands - (1 if skip_finest else 0)
    total = n_proc + decomp.n_bands  # per processed band + per collapse level
    step = 0

    def tick(n=1):
        nonlocal step
        step += n
        if progress is not None:
            progress(min(step, total), total)

    if progress is not None:
        progress(0, total)

    sig = cfg.sigma_spatial
    # Phase-shift each band by its temporally-filtered, amplitude-weighted phase.
    # Everything is vectorised over the whole (T, h, w) stack -- no per-frame
    # Python loop -- which is what makes a band change feel interactive.
    mag_bands: list[np.ndarray] = []
    for k in range(decomp.n_bands):
        # Finest level is noise-dominated: optionally leave it unmagnified.
        if skip_finest and k == 0:
            mag_bands.append(decomp.band[k])
            continue

        fcos = temporal_bandpass(decomp.phase_cos[k], cfg.f_lo, cfg.f_hi, fps,
                                 mode=cfg.temporal_filter, order=cfg.fir_order)
        fsin = temporal_bandpass(decomp.phase_sin[k], cfg.f_lo, cfg.f_hi, fps,
                                 mode=cfg.temporal_filter, order=cfg.fir_order)

        if sig > 0:
            # Amplitude-weighted spatial blur, done for all frames at once with a
            # separable Gaussian along the spatial axes only (sigma 0 in time).
            amp = np.sqrt(decomp.band[k] ** 2 + decomp.riesz_x[k] ** 2
                          + decomp.riesz_y[k] ** 2)
            den = gaussian_filter(amp, sigma=(0, sig, sig), mode="reflect") + 1e-9
            fcos = gaussian_filter(fcos * amp, sigma=(0, sig, sig), mode="reflect") / den
            fsin = gaussian_filter(fsin * amp, sigma=(0, sig, sig), mode="reflect") / den
            del amp, den

        mag = phase_shift_real_part(
            decomp.band[k], decomp.riesz_x[k], decomp.riesz_y[k],
            cfg.alpha * fcos, cfg.alpha * fsin).astype(np.float32)
        mag_bands.append(mag)
        tick()

    # Collapse all frames at once, per level, convolving only the spatial axes.
    levels_stacks = mag_bands + [decomp.residual]
    return _collapse_batch(levels_stacks, tick).astype(np.float32)


_directL2 = (directL * 2.0)[None, :, :]   # synthesis lowpass (energy-compensated)
_directH = directH[None, :, :]            # synthesis highpass


def _reflect_spatial(a: np.ndarray, pad: int) -> np.ndarray:
    return np.pad(a, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")


def _collapse_batch(levels_stacks: list[np.ndarray], tick=None) -> np.ndarray:
    """Collapse a Laplacian pyramid for a whole clip at once.

    Each entry is a (T, h, w) stack. Mirrors pyramid.collapse_pyramid but runs
    the 9x9 synthesis convolutions over all frames in one FFT call per level
    (axes=(1,2)), which is far faster than looping collapse_pyramid per frame.
    """
    lo = np.asarray(levels_stacks[-1], dtype=np.float32)
    for k in range(len(levels_stacks) - 2, -1, -1):
        band = np.asarray(levels_stacks[k], dtype=np.float32)
        T, h, w = band.shape
        up = np.zeros((T, h, w), dtype=np.float32)
        up[:, 0::2, 0::2] = lo
        lo = (fftconvolve(_reflect_spatial(up, 4), _directL2, mode="valid", axes=(1, 2))
              + fftconvolve(_reflect_spatial(band, 4), _directH, mode="valid", axes=(1, 2)))
        if tick is not None:
            tick()
    return lo


_ARRAY_GROUPS = ("band", "riesz_x", "riesz_y", "phase_cos", "phase_sin")


def save_decomposition(decomp: Decomposition, cache_dir: str) -> None:
    """Persist a Decomposition to disk (one .npy per level array + a manifest).

    Lets the viewer reload the expensive decomposition and only re-run temporal
    filtering + collapse when the band changes.
    """
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    manifest = {
        "fps": decomp.fps, "min_size": decomp.min_size, "n_frames": decomp.n_frames,
        "level_shapes": [list(s) for s in decomp.level_shapes], "n_bands": decomp.n_bands,
    }
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for group in _ARRAY_GROUPS:
        for k, arr in enumerate(getattr(decomp, group)):
            np.save(d / f"{group}_{k}.npy", arr)
    np.save(d / "residual.npy", decomp.residual)


def load_decomposition(cache_dir: str, mmap: bool = True) -> Decomposition:
    """Reload a cached Decomposition. mmap=True keeps arrays on disk (lazy read)."""
    d = Path(cache_dir)
    m = json.loads((d / "manifest.json").read_text())
    mode = "r" if mmap else None
    n = m["n_bands"]
    arrays = {g: [np.load(d / f"{g}_{k}.npy", mmap_mode=mode) for k in range(n)]
              for g in _ARRAY_GROUPS}
    residual = np.load(d / "residual.npy", mmap_mode=mode)
    return Decomposition(
        fps=m["fps"], min_size=m["min_size"], n_frames=m["n_frames"],
        level_shapes=[tuple(s) for s in m["level_shapes"]],
        band=arrays["band"], riesz_x=arrays["riesz_x"], riesz_y=arrays["riesz_y"],
        phase_cos=arrays["phase_cos"], phase_sin=arrays["phase_sin"], residual=residual)


def magnify_clip(clip, cfg: MagnifyConfig, progress=None):
    """Convenience: decompose + magnify a Clip, returning uint8 RGB frames.

    Recombines the magnified luma with the clip's untouched chroma.
    """
    from .io import yiq_to_rgb  # local import to avoid a hard av dependency in core

    cfg.fps = cfg.fps or clip.fps
    cfg.validate()
    decomp = decompose(clip.luma, fps=clip.fps, min_size=cfg.min_size, progress=progress)
    luma_out = magnify_luma(decomp, cfg, progress=progress)

    frames = []
    for t in range(clip.n_frames):
        yiq = np.dstack([luma_out[t], clip.chroma[t]])
        rgb = np.clip(yiq_to_rgb(yiq), 0.0, 1.0)
        frames.append((rgb * 255.0 + 0.5).astype(np.uint8))
    return frames
