"""Per-pixel phase time-series extraction and spectra -- the spectrum probe.

This is the product-defining feature: click a pixel, see the temporal phase
signal at that location and its amplitude spectrum, so you can pick the band to
magnify. Treat it as first-class, not a debug tool.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .magnify import Decomposition


@dataclass
class ProbeResult:
    x: int                    # queried full-res coordinates
    y: int
    level: int                # pyramid level used
    fps: float
    time: np.ndarray          # (T,) seconds
    signal: np.ndarray        # (T,) signed phase along the dominant orientation (radians)
    freqs: np.ndarray         # (F,) Hz, one-sided
    amplitude: np.ndarray     # (F,) one-sided amplitude spectrum of `signal`
    level_amplitudes: np.ndarray  # mean monogenic amplitude per level at this point


def _to_level_coords(x: int, y: int, level: int, shape: tuple[int, int]) -> tuple[int, int]:
    """Map full-res (x, y) to integer coords at a pyramid level (2x per level)."""
    px = int(round(x / (2 ** level)))
    py = int(round(y / (2 ** level)))
    h, w = shape
    return min(max(px, 0), w - 1), min(max(py, 0), h - 1)


def _mean_amplitude_at(decomp: Decomposition, k: int, py: int, px: int,
                       radius: int) -> float:
    """Time-mean monogenic amplitude in a small window (for level auto-select)."""
    h, w = decomp.level_shapes[k]
    y0, y1 = max(py - radius, 0), min(py + radius + 1, h)
    x0, x1 = max(px - radius, 0), min(px + radius + 1, w)
    band = decomp.band[k][:, y0:y1, x0:x1]
    rx = decomp.riesz_x[k][:, y0:y1, x0:x1]
    ry = decomp.riesz_y[k][:, y0:y1, x0:x1]
    return float(np.mean(np.sqrt(band ** 2 + rx ** 2 + ry ** 2)))


def _dominant_projection(pc: np.ndarray, ps: np.ndarray) -> np.ndarray:
    """Project the 2-D quaternionic phase (pc, ps)(t) onto its principal axis.

    Orientation theta is ~constant for a given structure, so (pc, ps) trace a
    line through the origin; its first principal component is a signed 1-D
    motion signal free of orientation-sign ambiguity.
    """
    m = np.stack([pc - pc.mean(), ps - ps.mean()], axis=1)  # (T, 2)
    if np.allclose(m, 0):
        return np.zeros(pc.shape[0], dtype=np.float64)
    _, _, vt = np.linalg.svd(m, full_matrices=False)
    d = vt[0]
    # Sign convention: make the largest-magnitude swing positive for stability.
    sig = m @ d
    if sig[np.argmax(np.abs(sig))] < 0:
        sig = -sig
    return sig


def probe_point(decomp: Decomposition, x: int, y: int, level: int | None = None,
                radius: int = 0, fps: float | None = None) -> ProbeResult:
    """Extract the phase signal + amplitude spectrum at a full-res pixel.

    level=None auto-selects the pyramid level with the strongest local amplitude
    (the most informative scale). radius>0 does an amplitude-weighted average
    over a (2r+1) window at the chosen level.
    """
    fps = fps or decomp.fps
    n_bands = decomp.n_bands

    # Mean amplitude at this location on every band level (for the UI + auto-pick).
    level_amps = np.array([
        _mean_amplitude_at(decomp, k, *reversed(_to_level_coords(x, y, k, decomp.level_shapes[k])), 1)
        for k in range(n_bands)
    ])
    if level is None:
        level = int(np.argmax(level_amps))
    level = min(max(level, 0), n_bands - 1)

    px, py = _to_level_coords(x, y, level, decomp.level_shapes[level])

    if radius <= 0:
        pc = decomp.phase_cos[level][:, py, px].astype(np.float64)
        ps = decomp.phase_sin[level][:, py, px].astype(np.float64)
    else:
        h, w = decomp.level_shapes[level]
        y0, y1 = max(py - radius, 0), min(py + radius + 1, h)
        x0, x1 = max(px - radius, 0), min(px + radius + 1, w)
        pc_r = decomp.phase_cos[level][:, y0:y1, x0:x1].astype(np.float64)
        ps_r = decomp.phase_sin[level][:, y0:y1, x0:x1].astype(np.float64)
        # amplitude weight = time-mean monogenic amplitude over the window
        band = decomp.band[level][:, y0:y1, x0:x1]
        rx = decomp.riesz_x[level][:, y0:y1, x0:x1]
        ry = decomp.riesz_y[level][:, y0:y1, x0:x1]
        wgt = np.mean(np.sqrt(band ** 2 + rx ** 2 + ry ** 2), axis=0)  # (h,w)
        wsum = wgt.sum() + 1e-12
        pc = (pc_r * wgt).reshape(pc_r.shape[0], -1).sum(1) / wsum
        ps = (ps_r * wgt).reshape(ps_r.shape[0], -1).sum(1) / wsum

    signal = _dominant_projection(pc, ps)
    freqs, amp = phase_spectrum(signal, fps)
    T = decomp.n_frames
    return ProbeResult(x=x, y=y, level=level, fps=fps,
                       time=np.arange(T) / fps, signal=signal,
                       freqs=freqs, amplitude=amp, level_amplitudes=level_amps)


def phase_spectrum(signal: np.ndarray, fps: float):
    """One-sided amplitude spectrum of a signal (Hann window, detrended)."""
    sig = np.asarray(signal, dtype=np.float64)
    sig = sig - np.mean(sig)
    n = sig.size
    if n < 4:
        return np.array([0.0]), np.array([0.0])
    win = np.hanning(n)
    spec = np.fft.rfft(sig * win)
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)
    amp = 2.0 * np.abs(spec) / win.sum()  # window-corrected amplitude
    return freqs, amp


def dominant_frequency(result: ProbeResult, fmin: float = 0.0, fmax: float | None = None) -> float:
    """Peak frequency of the probe spectrum within an optional [fmin, fmax] range."""
    freqs, amp = result.freqs, result.amplitude.copy()
    mask = freqs >= max(fmin, 1e-9)
    if fmax is not None:
        mask &= freqs <= fmax
    if not np.any(mask):
        return 0.0
    idx = np.where(mask)[0]
    return float(freqs[idx[np.argmax(amp[idx])]])
