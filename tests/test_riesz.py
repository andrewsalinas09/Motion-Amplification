"""Riesz measurement tests: the quaternionic phase difference of a sub-pixel
translation must be proportional to the translation (this validates the core
measurement of the whole instrument)."""
import numpy as np
import pytest

from motionmag.pyramid import build_pyramid
from motionmag.riesz import (
    riesz_transform, phase_difference_and_amplitude, phase_shift_real_part,
    amplitude_weighted_blur, gaussian_kernel,
)


def _fourier_shift(im, dx, dy):
    """Sub-pixel translate via a Fourier phase ramp (dx, dy in pixels)."""
    h, w = im.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    ramp = np.exp(-2j * np.pi * (fx * dx + fy * dy))
    return np.real(np.fft.ifft2(np.fft.fft2(im) * ramp))


def _grating(shape, fx, fy):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    return (0.5 + 0.4 * np.cos(2 * np.pi * (fx * xx + fy * yy))).astype(np.float32)


def _weighted_mean(field, weight, margin=16):
    c = field[margin:-margin, margin:-margin]
    w = weight[margin:-margin, margin:-margin]
    return float(np.sum(c * w) / np.sum(w))


@pytest.mark.parametrize("d", [0.0, 0.1, 0.2, 0.3])
def test_horizontal_shift_phase_proportional(d):
    # Horizontal grating (vertical stripes), frequency f cycles/px along x.
    f = 0.12
    ref = _grating((160, 160), f, 0.0)
    shifted = _fourier_shift(ref, d, 0.0).astype(np.float32)

    lvl_ref = build_pyramid(ref)[0]
    lvl_sh = build_pyramid(shifted)[0]
    r1r, r2r = riesz_transform(lvl_ref)
    r1s, r2s = riesz_transform(lvl_sh)
    pc, ps, amp = phase_difference_and_amplitude(lvl_sh, r1s, r2s, lvl_ref, r1r, r2r)

    measured = _weighted_mean(pc, amp)      # phi*cos(theta), motion is along x
    expected = 2 * np.pi * f * d            # phase shift of a grating translated by d
    assert abs(measured - expected) < 0.06 * (abs(expected) + 0.02)
    # Cross component (orthogonal orientation) stays near zero.
    assert abs(_weighted_mean(ps, amp)) < 0.02


def test_vertical_shift_uses_y_component():
    # Vertical grating (horizontal stripes) shifted along y -> phase in sin comp.
    f, d = 0.12, 0.25
    ref = _grating((160, 160), 0.0, f)
    shifted = _fourier_shift(ref, 0.0, d).astype(np.float32)
    lr, ls = build_pyramid(ref)[0], build_pyramid(shifted)[0]
    r1r, r2r = riesz_transform(lr)
    r1s, r2s = riesz_transform(ls)
    pc, ps, amp = phase_difference_and_amplitude(ls, r1s, r2s, lr, r1r, r2r)
    expected = 2 * np.pi * f * d
    assert abs(_weighted_mean(ps, amp) - expected) < 0.06 * expected
    assert abs(_weighted_mean(pc, amp)) < 0.02


def test_zero_shift_zero_phase():
    ref = _grating((128, 128), 0.1, 0.05)
    lr = build_pyramid(ref)[0]
    r1, r2 = riesz_transform(lr)
    pc, ps, amp = phase_difference_and_amplitude(lr, r1, r2, lr, r1, r2)
    assert np.max(np.abs(pc)) < 1e-4
    assert np.max(np.abs(ps)) < 1e-4


def test_phase_shift_identity_roundtrip():
    # Shifting a coefficient by +phase then interpreting: zero phase returns the
    # original real part exactly.
    rng = np.random.default_rng(0)
    real = rng.standard_normal((32, 32)).astype(np.float32)
    rx = rng.standard_normal((32, 32)).astype(np.float32)
    ry = rng.standard_normal((32, 32)).astype(np.float32)
    zero = np.zeros((32, 32), dtype=np.float32)
    out = phase_shift_real_part(real, rx, ry, zero, zero)
    assert np.allclose(out, real, atol=1e-6)


def test_amplitude_weighted_blur_ignores_low_amplitude():
    # A region with zero amplitude must not pull the smoothed phase toward its
    # (meaningless) value.
    phase = np.ones((40, 40), dtype=np.float32)
    phase[:, 20:] = -5.0            # garbage phase on the right half
    amp = np.ones((40, 40), dtype=np.float32)
    amp[:, 20:] = 0.0              # ...but it has no amplitude
    k = gaussian_kernel(2.0)
    out = amplitude_weighted_blur(phase, amp, k)
    # Left-half interior stays ~1 despite the neighbouring garbage.
    assert abs(out[20, 10] - 1.0) < 0.05
