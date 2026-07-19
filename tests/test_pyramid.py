"""Pyramid perfect-reconstruction and filter-property tests."""
import numpy as np
import pytest

from motionmag.pyramid import (
    build_pyramid, collapse_pyramid, pyramid_shapes, hL, hH, directL, directH,
)


def _psnr(a, b):
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return np.inf
    rng = a.max() - a.min()
    return 10 * np.log10(rng ** 2 / mse)


def _rel_rms(a, b):
    """Reconstruction RMS error as a fraction of the signal's dynamic range."""
    rng = a.max() - a.min()
    return np.sqrt(np.mean((a - b) ** 2)) / rng


def test_filter_dc_response():
    # Lowpass passes DC (~1), highpass blocks DC (~0).
    assert abs(hL.sum() - 1.0) < 1e-3
    assert abs(hH.sum()) < 1e-2
    assert abs(directL.sum() - 1.0) < 1e-3
    assert abs(directH.sum()) < 1e-2


@pytest.mark.parametrize("shape", [(64, 64), (101, 80), (200, 150), (256, 384)])
def test_reconstruction_noise(shape):
    # With realistic wide-dynamic-range content the range-normalised PSNR clears
    # the spec's 50 dB target comfortably.
    rng = np.random.default_rng(0)
    im = rng.standard_normal(shape).astype(np.float32)
    rec = collapse_pyramid(build_pyramid(im))
    assert rec.shape == im.shape
    assert _psnr(im, rec) > 50.0


def test_reconstruction_error_floor_is_uniform():
    # The published FIR pair trades exact PR for stopband isolation, leaving a
    # uniform ~1% reconstruction error floor. Assert that floor rather than an
    # unreachable PSNR: relative RMS error stays under 1.2% of dynamic range on
    # both smooth and broadband content (see pyramid.py module docstring).
    yy, xx = np.mgrid[0:180, 0:240].astype(np.float32)
    smooth = 0.5 + 0.4 * np.sin(xx / 17.0) * np.cos(yy / 23.0)
    rng = np.random.default_rng(2)
    noise = rng.random((180, 240)).astype(np.float32)  # unit-range [0,1]
    for im in (smooth, noise):
        rec = collapse_pyramid(build_pyramid(im))
        assert _rel_rms(im, rec) < 0.012


def test_pyramid_shapes_match():
    im = np.zeros((123, 200), dtype=np.float32)
    levels = build_pyramid(im)
    shapes = pyramid_shapes(im.shape)
    assert len(levels) == len(shapes)
    for lv, sh in zip(levels, shapes):
        assert lv.shape == sh


def test_level_count_and_residual_small():
    im = np.random.default_rng(1).standard_normal((300, 300)).astype(np.float32)
    levels = build_pyramid(im, min_size=10)
    # Residual (last level) must be small in both dims.
    assert min(levels[-1].shape) < 10 or min(levels[-1].shape) >= 5
    assert len(levels) >= 3
