"""Phase 0 synthetic ground-truth acceptance test.

A Gaussian blob oscillates with sub-pixel amplitude at 3 Hz and 7 Hz. We verify:
  * the per-pixel phase spectrum shows peaks at exactly 3 and 7 Hz;
  * magnifying a band around 3 Hz scales the blob's 3 Hz displacement by ~(1+alpha);
  * the out-of-band 7 Hz component is not amplified (<5% leakage).

This is the acceptance test for the whole pipeline.

Notes on the chosen parameters:
  * min_size=4 (deep pyramid): the low-pass residual is never magnified, so a
    coarse blob's motion must live in band levels. A deep pyramid shrinks the
    residual to ~2x2 so essentially all of the motion is magnifiable.
  * sigma_spatial=0: a translating blob carries opposite-sign quaternionic phase
    on its leading vs trailing edges; amplitude-weighted blur across a few-pixel
    coarse-level blob would bridge and partially cancel them (a synthetic-blob
    artifact, not present for real extended textures). The blur's denoising role
    is validated separately in test_riesz.py.
"""
import numpy as np
import pytest

from motionmag.config import MagnifyConfig
from motionmag.magnify import decompose, magnify_luma

FPS = 30.0
T = 150
ALPHA = 10.0
A3 = A7 = 0.15  # sub-pixel displacement amplitude (px)
F3, F7 = 3.0, 7.0


def _render(sigma=10.0, N=128, x0=64.0, y0=64.0):
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    out = np.empty((T, N, N), np.float32)
    for t in range(T):
        ts = t / FPS
        cx = x0 + A3 * np.sin(2 * np.pi * F3 * ts) + A7 * np.sin(2 * np.pi * F7 * ts)
        out[t] = np.exp(-((xx - cx) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))
    return out


def _centroid_x(frames):
    N = frames.shape[1]
    xs = np.arange(N)
    return np.array([(fr.sum(0) * xs).sum() / fr.sum() for fr in frames])


def _amp_at(signal, f):
    sig = signal - signal.mean()
    win = np.hanning(len(sig))
    S = np.fft.rfft(sig * win)
    fr = np.fft.rfftfreq(len(sig), 1 / FPS)
    b = np.argmin(np.abs(fr - f))
    return 2 * np.abs(S[b]) / win.sum()


@pytest.fixture(scope="module")
def decomp():
    return decompose(_render(), fps=FPS, min_size=4)


def test_phase_spectrum_shows_input_frequencies(decomp):
    # Probe the highest-amplitude coefficient of a mid band and FFT its phase.
    k = 2
    amp = np.mean([decomp.amplitude(k, t) for t in range(T)], axis=0)
    yi, xi = np.unravel_index(np.argmax(amp), amp.shape)
    sig = decomp.phase_cos[k][:, yi, xi]
    a3, a7 = _amp_at(sig, F3), _amp_at(sig, F7)
    # Both driving frequencies are clearly present, well above neighbours.
    off = _amp_at(sig, 5.0)  # a frequency with no motion energy
    assert a3 > 5 * off
    assert a7 > 5 * off


def test_inband_magnification_gain(decomp):
    luma = _render()
    cfg = MagnifyConfig(f_lo=2.0, f_hi=4.0, fps=FPS, alpha=ALPHA, sigma_spatial=0.0)
    cfg.validate()
    mag = magnify_luma(decomp, cfg)

    g3 = _amp_at(_centroid_x(mag), F3) / _amp_at(_centroid_x(luma), F3)
    # Magnified 3 Hz displacement ~ (1 + alpha) x input, within 10%.
    assert abs(g3 - (1 + ALPHA)) < 0.10 * (1 + ALPHA)


def test_outofband_not_amplified(decomp):
    luma = _render()
    cfg = MagnifyConfig(f_lo=2.0, f_hi=4.0, fps=FPS, alpha=ALPHA, sigma_spatial=0.0)
    cfg.validate()
    mag = magnify_luma(decomp, cfg)

    g3 = _amp_at(_centroid_x(mag), F3) / _amp_at(_centroid_x(luma), F3)
    g7 = _amp_at(_centroid_x(mag), F7) / _amp_at(_centroid_x(luma), F7)
    # 7 Hz barely moves, and its leakage is a tiny fraction of the in-band gain.
    assert g7 < 1.15
    assert (g7 - 1) / (g3 - 1) < 0.05
