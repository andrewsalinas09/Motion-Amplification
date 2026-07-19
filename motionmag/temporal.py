"""Temporal band-pass filtering of the phase signals.

Two interchangeable modes behind one interface so the prototype can A/B them:
  - FIR zero-phase (filtfilt over the whole clip) -- the primary offline mode.
  - IIR Butterworth (filtfilt) -- the mode that will ship on the phone.

All filters operate along axis 0 (time). The passband must exclude DC; f_lo <= 0
is invalid (a static phase offset is not motion).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, firwin, sosfiltfilt, welch


def design_fir_bandpass(f_lo: float, f_hi: float, fps: float,
                        order: int | None = None, n_frames: int | None = None) -> np.ndarray:
    """Windowed-sinc FIR band-pass taps.

    Order is derived from bandwidth if not given (transition ~ passband/2), then
    clamped so filtfilt is valid for the available number of frames.
    """
    nyq = fps / 2.0
    if not (0 < f_lo < f_hi < nyq):
        raise ValueError(f"require 0 < f_lo < f_hi < Nyquist({nyq:.3f}); got {f_lo},{f_hi}")
    if order is None:
        transition = max((f_hi - f_lo) / 2.0, 0.1)
        numtaps = int(np.ceil(3.3 / (transition / nyq)))
    else:
        numtaps = int(order)
    numtaps |= 1  # firwin bandpass needs an odd length (Type I)
    if n_frames is not None:
        # filtfilt needs padlen (~3*numtaps) < signal length.
        max_taps = max(3, ((n_frames - 1) // 3))
        if numtaps > max_taps:
            numtaps = max_taps | 1
    return firwin(numtaps, [f_lo, f_hi], pass_zero=False, fs=fps, window="hann")


def fir_bandpass(signal: np.ndarray, taps: np.ndarray, axis: int = 0) -> np.ndarray:
    """Zero-phase FIR filtering (forward-backward). filtfilt gives zero lag."""
    padlen = 3 * (len(taps) - 1)
    padlen = min(padlen, signal.shape[axis] - 1)
    return filtfilt(taps, [1.0], signal, axis=axis, padlen=padlen).astype(signal.dtype, copy=False)


def iir_bandpass(signal: np.ndarray, f_lo: float, f_hi: float, fps: float,
                 order: int = 2, axis: int = 0) -> np.ndarray:
    """Zero-phase Butterworth band-pass (SOS filtfilt for numerical stability)."""
    nyq = fps / 2.0
    if not (0 < f_lo < f_hi < nyq):
        raise ValueError(f"require 0 < f_lo < f_hi < Nyquist({nyq:.3f})")
    sos = butter(order, [f_lo / nyq, f_hi / nyq], btype="band", output="sos")
    padlen = min(3 * (sos.shape[0] * 2), signal.shape[axis] - 1)
    return sosfiltfilt(sos, signal, axis=axis, padlen=padlen).astype(signal.dtype, copy=False)


def temporal_bandpass(signal: np.ndarray, f_lo: float, f_hi: float, fps: float,
                      mode: str = "fir", order: int | None = None, axis: int = 0) -> np.ndarray:
    """Dispatch to the selected temporal filter mode.

    The per-pixel temporal mean is removed first: we only ever want the band
    (AC) content, and explicit DC removal guarantees no static phase offset
    leaks through a short FIR's imperfect stopband to be magnified statically.
    """
    signal = signal - np.mean(signal, axis=axis, keepdims=True)
    if mode == "fir":
        taps = design_fir_bandpass(f_lo, f_hi, fps, order=order, n_frames=signal.shape[axis])
        return fir_bandpass(signal, taps, axis=axis)
    if mode == "iir":
        return iir_bandpass(signal, f_lo, f_hi, fps, order=order or 2, axis=axis)
    raise ValueError(f"unknown temporal filter mode: {mode!r}")


def notch_filter(signal: np.ndarray, freqs, fps: float, bw: float = 0.5,
                 axis: int = 0) -> np.ndarray:
    """Apply narrow band-stop notches at the given frequencies (Hz)."""
    out = signal
    nyq = fps / 2.0
    for f0 in np.atleast_1d(freqs):
        lo, hi = (f0 - bw / 2) / nyq, (f0 + bw / 2) / nyq
        lo, hi = max(lo, 1e-4), min(hi, 0.999)
        if lo >= hi:
            continue
        sos = butter(2, [lo, hi], btype="bandstop", output="sos")
        padlen = min(3 * (sos.shape[0] * 2), out.shape[axis] - 1)
        out = sosfiltfilt(sos, out, axis=axis, padlen=padlen)
    return out.astype(signal.dtype, copy=False)


def pacing_stats(pts: np.ndarray) -> dict:
    """Robust frame-pacing statistics from per-frame PTS (seconds).

    Uses the median inter-frame interval as the nominal period so a few gross
    outliers (e.g. a poster frame or a capture pause) don't dominate. Reports
    the true effective fps, the robust jitter (MAD-based), and any large gaps.
    """
    pts = np.asarray(pts, dtype=np.float64)
    dt = np.diff(pts)
    if dt.size == 0:
        return {"effective_fps": None}
    nominal = float(np.median(dt))
    mad = float(np.median(np.abs(dt - nominal)))
    # normal-consistent sigma estimate, robust to outliers
    jitter_frac = (1.4826 * mad) / nominal if nominal > 0 else np.inf
    gap_idx = np.where(np.abs(dt - nominal) > max(0.5 * nominal, 5 * 1.4826 * mad + 1e-9))[0]
    return {
        "effective_fps": 1.0 / nominal if nominal > 0 else None,
        "nominal_dt": nominal,
        "jitter_frac": jitter_frac,          # robust std as fraction of period
        "std_frac": float(np.std(dt) / nominal) if nominal > 0 else np.inf,
        "max_dev": float(np.max(np.abs(dt - nominal))),
        "n_gaps": int(gap_idx.size),
        "gap_indices": gap_idx.tolist(),
    }


def detect_flicker(mean_luma: np.ndarray, fps: float, passband: tuple[float, float] | None = None,
                   prominence_ratio: float = 6.0):
    """Find narrowband spectral peaks in the global mean-luminance signal.

    Returns a list of (frequency_hz, relative_prominence). If a passband is
    given, only peaks inside it are returned (the ones that would actually be
    magnified into global strobing).
    """
    sig = np.asarray(mean_luma, dtype=np.float64)
    sig = sig - sig.mean()
    nperseg = min(len(sig), 256)
    freqs, psd = welch(sig, fs=fps, nperseg=nperseg)
    med = np.median(psd) + 1e-20
    peaks = []
    for i in range(1, len(freqs) - 1):
        if psd[i] > psd[i - 1] and psd[i] > psd[i + 1] and psd[i] / med > prominence_ratio:
            if passband is None or (passband[0] <= freqs[i] <= passband[1]):
                peaks.append((float(freqs[i]), float(psd[i] / med)))
    peaks.sort(key=lambda p: -p[1])
    return peaks
