"""GPU (torch) path must match the canonical NumPy path within tolerance.

Skipped automatically when CUDA / torch is unavailable.
"""
import numpy as np
import pytest

from motionmag import gpu
from motionmag.config import MagnifyConfig
from motionmag.magnify import decompose, magnify_luma

pytestmark = pytest.mark.skipif(not gpu.is_available(), reason="CUDA/torch not available")

FPS, T, N = 30.0, 80, 128


def _blob_clip():
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    out = np.empty((T, N, N), np.float32)
    for t in range(T):
        ts = t / FPS
        cx = N / 2 + 0.3 * np.sin(2 * np.pi * 3 * ts) + 0.2 * np.sin(2 * np.pi * 7 * ts)
        out[t] = np.exp(-((xx - cx) ** 2 + (yy - N / 2) ** 2) / (2 * 8.0 ** 2))
    return out


def _rel(a, b):
    return np.abs(a - b).max() / (np.abs(a).max() + 1e-12)


@pytest.fixture(scope="module")
def clips():
    luma = _blob_clip()
    return luma, decompose(luma, fps=FPS, min_size=8), gpu.decompose_gpu(luma, fps=FPS, min_size=8)


def test_decompose_coefficients_match(clips):
    _, dc, dg = clips
    assert dc.n_bands == dg.n_bands
    for k in range(dc.n_bands):
        assert _rel(dc.band[k], dg.band[k]) < 1e-4
        assert _rel(dc.riesz_x[k], dg.riesz_x[k]) < 1e-4
        assert _rel(dc.riesz_y[k], dg.riesz_y[k]) < 1e-4
    assert _rel(dc.residual, dg.residual) < 1e-4


def test_magnify_output_matches(clips):
    _, dc, dg = clips
    cfg = MagnifyConfig(f_lo=2.0, f_hi=4.0, fps=FPS, alpha=20, sigma_spatial=2.0, min_size=8)
    m_cpu = magnify_luma(dc, cfg)
    m_gpu = gpu.magnify_luma_gpu(dg, cfg)
    # Final magnified frames are what matter; must match within 1e-4.
    assert _rel(m_cpu, m_gpu) < 1e-4


def test_magnify_output_matches_iir(clips):
    _, dc, dg = clips
    cfg = MagnifyConfig(f_lo=2.0, f_hi=4.0, fps=FPS, alpha=15, sigma_spatial=0.0,
                        temporal_filter="iir", min_size=8)
    assert _rel(magnify_luma(dc, cfg), gpu.magnify_luma_gpu(dg, cfg)) < 1e-4


def test_gpu_decomp_feeds_probe(clips):
    # A GPU decomposition is a normal Decomposition -> probe works on it.
    from motionmag.probe import probe_point, dominant_frequency
    _, _, dg = clips
    res = probe_point(dg, x=76, y=64, radius=2)
    assert abs(dominant_frequency(res, 2.0, 4.0) - 3.0) < 0.6
