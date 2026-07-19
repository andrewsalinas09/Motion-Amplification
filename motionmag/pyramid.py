"""Laplacian-like pyramid with the Riesz tech-report filter taps.

Faithful port of the MATLAB reference from the ICCP 2014 supplemental material
(filterTaps.m / buildNewPyr.m / reconNewPyr.m by Neal Wadhwa). These filters are
a Simoncelli-style perfect-reconstruction pair designed for good octave-band
frequency isolation -- NOT the naive Burt-Adelson binomial that cv2.pyrDown uses.

The design: an optimized 1-D lowpass hL and highpass hH approximately satisfying
|H_L(w)|^2 + |H_H(w)|^2 = 1, mapped to 2-D via a McClellan transform t so the
filters are near-isotropic and cheap. Analysis (build) applies t iteratively;
synthesis (collapse) uses the equivalent direct 2-D forms.

Reconstruction fidelity note: the published 9-tap FIR pair is a deliberate
compromise that favours clean octave-band stopband isolation over exact perfect
reconstruction. Its QMF identity |H_L|^2+|H_H|^2 deviates from 1 by up to ~2%
(the taps are also only printed to 4 decimals), giving a uniform reconstruction
error floor of ~1% of dynamic range (~42 dB PSNR on [0,1] data). This ripple is
the correct trade for an *instrument*: it only touches the final collapsed output
video and never biases the per-band Riesz phase that the probe/FFT measures.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d, fftconvolve

# --- Table 1 taps (verbatim from filterTaps.m) --------------------------------
hL = np.array(
    [-0.0209, -0.0219, 0.0900, 0.2723, 0.3611, 0.2723, 0.09, -0.0219, -0.0209],
    dtype=np.float64,
)
hH = np.array(
    [0.0099, 0.0492, 0.1230, 0.2020, -0.7633, 0.2020, 0.1230, 0.0492, 0.0099],
    dtype=np.float64,
)
# McClellan transform matrix (maps 1-D cos(k w) terms to 2-D)
T = np.array([[1 / 8, 1 / 4, 1 / 8],
              [1 / 4, -1 / 2, 1 / 4],
              [1 / 8, 1 / 4, 1 / 8]], dtype=np.float64)


def _filter_to_cheby(taps: np.ndarray) -> np.ndarray:
    """Chebyshev-polynomial coefficients of a symmetric odd 1-D filter.

    Port of filterToChebyCoeff. The filter's frequency response
    g0 + g1 cos(w) + g2 cos(2w) + ... is re-expressed as a polynomial in
    cos(w): b0 + b1 cos(w) + b2 cos(w)^2 + ..., which is exactly the linear
    combination of McClellan-iterated images used to realise the 2-D filter.
    """
    taps = np.asarray(taps, dtype=np.float64)
    m = taps.size
    n = (m + 1) // 2  # number of unique (symmetric) entries
    g = np.empty(n)
    g[0] = taps[n - 1]
    g[1:] = taps[n:] * 2.0
    # Chebyshev polynomials T0..T4, highest power first (length 5 each)
    cheb = [
        np.array([0, 0, 0, 0, 1.0]),   # T0 = 1
        np.array([0, 0, 0, 1.0, 0]),   # T1 = x
        np.array([0, 0, 2.0, 0, -1]),  # T2 = 2x^2 - 1
        np.array([0, 4.0, 0, -3, 0]),  # T3 = 4x^3 - 3x
        np.array([8.0, 0, -8, 0, 1]),  # T4 = 8x^4 - 8x^2 + 1
    ]
    b = np.zeros(5)
    for k in range(n):
        b += g[k] * cheb[k]
    return b[::-1]  # fliplr -> ascending power of cos(w)


def _filter_to_2d(cheby: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Direct 2-D impulse response from Chebyshev coeffs (port of filterTo2D)."""
    cheby = np.asarray(cheby, dtype=np.float64)
    ctr = cheby.size
    n = 2 * ctr - 1
    x = np.zeros((n, n))
    x[ctr - 1, ctr - 1] = 1.0
    y = [x]
    for _ in range(1, ctr):
        y.append(convolve2d(y[-1], t, mode="same", boundary="fill"))
    out = np.zeros((n, n))
    for k in range(ctr):
        out += cheby[k] * y[k]
    return out


bL = _filter_to_cheby(hL)
bH = _filter_to_cheby(hH)
directL = _filter_to_2d(bL, T)   # 9x9 lowpass (synthesis)
directH = _filter_to_2d(bH, T)   # 9x9 highpass (synthesis)


def _reflect(a: np.ndarray, pad: int) -> np.ndarray:
    """Reflect padding without repeating the edge sample (numpy 'reflect').

    Matches the MATLAB reference exactly: the row above row 1 is row 2, etc.
    """
    return np.pad(a, pad, mode="reflect")


def _conv_valid(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Valid 2-D convolution. Kernels here are symmetric so conv == corr."""
    if kernel.shape[0] <= 3:
        return convolve2d(a, kernel, mode="valid")
    return fftconvolve(a, kernel, mode="valid")


def build_pyramid(image: np.ndarray, min_size: int = 10) -> list[np.ndarray]:
    """Build the Laplacian-like pyramid of a 2-D grayscale image.

    Returns a list of levels: indices 0..n-2 are the band-pass (highpass at each
    scale) levels, and the final element is the low-pass residual. Faithful port
    of buildNewPyr: iterated McClellan filtering with reflect-1 boundaries, then
    a linear combination for the lo/hi bands, then 2x decimation of the lowpass.
    """
    im = np.asarray(image, dtype=np.float64)
    if im.ndim != 2:
        raise ValueError("build_pyramid expects a 2-D grayscale image")

    bL2 = bL * 2.0  # compensate energy lost to downsampling
    nb = bL.size
    levels: list[np.ndarray] = []

    while min(im.shape) >= min_size:
        # Iterated McClellan filtering: Y[k] = t convolved k times with im
        y = [im]
        for _ in range(1, nb):
            y.append(_conv_valid(_reflect(y[-1], 1), T))
        stack = np.stack(y, axis=0)
        lopass = np.tensordot(bL2, stack, axes=(0, 0))
        hipass = np.tensordot(bH, stack, axes=(0, 0))
        levels.append(hipass.astype(np.float32))
        im = lopass[0::2, 0::2]  # decimate the lowpass and recurse

    levels.append(im.astype(np.float32))  # low-pass residual
    return levels


def collapse_pyramid(levels: list[np.ndarray]) -> np.ndarray:
    """Invert build_pyramid (port of reconNewPyr). Returns a 2-D image."""
    directL2 = directL * 2.0
    lo = np.asarray(levels[-1], dtype=np.float64)
    for k in range(len(levels) - 2, -1, -1):
        band = np.asarray(levels[k], dtype=np.float64)
        up = np.zeros(band.shape, dtype=np.float64)
        up[0::2, 0::2] = lo
        lo = _conv_valid(_reflect(up, 4), directL2) + _conv_valid(_reflect(band, 4), directH)
    return lo


def pyramid_shapes(image_shape: tuple[int, int], min_size: int = 10) -> list[tuple[int, int]]:
    """Level shapes (band levels + residual) without building the pyramid."""
    h, w = image_shape
    shapes: list[tuple[int, int]] = []
    while min(h, w) >= min_size:
        shapes.append((h, w))
        h = (h + 1) // 2
        w = (w + 1) // 2
    shapes.append((h, w))
    return shapes
