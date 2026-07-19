"""Riesz transform, quaternionic phase, and phase-shift magnification.

Faithful port of the ICCP 2014 pseudocode helper functions. The monogenic /
quaternionic representation of a band-pass level is the triple (I, R1, R2) where
I is the level itself and R1, R2 are its two Riesz components. The *quaternionic
phase difference* between two frames' coefficients encodes the local sub-pixel
motion between them, which is the core measurement of this whole instrument.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve as _ndconv

# Approximate Riesz transform: two 3-tap finite-difference filters (tech report).
KERNEL_X = np.array([[0.0, 0.0, 0.0],
                     [0.5, 0.0, -0.5],
                     [0.0, 0.0, 0.0]], dtype=np.float64)
KERNEL_Y = np.array([[0.0, 0.5, 0.0],
                     [0.0, 0.0, 0.0],
                     [0.0, -0.5, 0.0]], dtype=np.float64)

_EPS = 1e-9


def riesz_transform(level: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (R1, R2), the two approximate Riesz components of a band level."""
    level = np.asarray(level, dtype=np.float32)
    r1 = _ndconv(level, KERNEL_X.astype(np.float32), mode="reflect")
    r2 = _ndconv(level, KERNEL_Y.astype(np.float32), mode="reflect")
    return r1, r2


def phase_difference_and_amplitude(
    cur_real: np.ndarray, cur_x: np.ndarray, cur_y: np.ndarray,
    prev_real: np.ndarray, prev_x: np.ndarray, prev_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quaternionic phase difference (cos/sin form) and amplitude between frames.

    Port of ComputePhaseDifferenceAndAmplitude. Returns
    (phase_difference_cos, phase_difference_sin, amplitude) where the first two
    are phi*cos(theta) and phi*sin(theta) -- the orientation-resolved phase that
    dodges angle wrapping. Computed from the quaternion conjugate product
    q_cur * conj(q_prev) under the constant-orientation assumption.
    """
    q_real = cur_real * prev_real + cur_x * prev_x + cur_y * prev_y
    q_x = -cur_real * prev_x + prev_real * cur_x
    q_y = -cur_real * prev_y + prev_real * cur_y

    q_amp = np.sqrt(q_real * q_real + q_x * q_x + q_y * q_y)
    # phase magnitude = angle of the quaternion. atan2(|imag|, real) is used
    # rather than acos(real/|q|): they are identical but atan2 is well
    # conditioned for the tiny per-frame angles here, whereas acos is singular
    # near 1 and amplifies float error (which then accumulates over the clip).
    orient_mag = np.sqrt(q_x * q_x + q_y * q_y)
    phase_difference = np.arctan2(orient_mag, q_real)

    orient_norm = orient_mag + _EPS
    cos_orientation = q_x / orient_norm
    sin_orientation = q_y / orient_norm

    phase_difference_cos = phase_difference * cos_orientation
    phase_difference_sin = phase_difference * sin_orientation
    amplitude = np.sqrt(q_amp)
    return phase_difference_cos, phase_difference_sin, amplitude


def phase_shift_real_part(
    riesz_real: np.ndarray, riesz_x: np.ndarray, riesz_y: np.ndarray,
    phase_cos: np.ndarray, phase_sin: np.ndarray,
) -> np.ndarray:
    """Phase-shift a Riesz coefficient by an imaginary quaternion, return real part.

    Port of PhaseShiftCoefficientRealPart: exponentiate the two-element phase
    (phase_cos, phase_sin) into a unit quaternion and multiply the coefficient,
    keeping only the real part -- this is the motion-magnified band level.
    """
    phase_magnitude = np.sqrt(phase_cos * phase_cos + phase_sin * phase_sin)
    exp_real = np.cos(phase_magnitude)
    # sin(|v|)/|v| -> 1 as |v|->0, so the shift vanishes where phase is zero.
    sinc = np.where(phase_magnitude > _EPS,
                    np.sin(phase_magnitude) / (phase_magnitude + _EPS),
                    0.0)
    exp_x = phase_cos * sinc
    exp_y = phase_sin * sinc
    return exp_real * riesz_real - exp_x * riesz_x - exp_y * riesz_y


def amplitude_weighted_blur(
    phase: np.ndarray, amplitude: np.ndarray, kernel: np.ndarray,
) -> np.ndarray:
    """Amplitude-weighted spatial smoothing (port of AmplitudeWeightedBlur).

    blur(phase * amplitude) / blur(amplitude): low-amplitude (textureless)
    regions have meaningless phase and must not contribute. Not optional -- it
    also cleans up errors from the various approximations.
    """
    denom = _ndconv(amplitude, kernel, mode="reflect")
    numer = _ndconv(phase * amplitude, kernel, mode="reflect")
    return numer / (denom + _EPS)


def gaussian_kernel(sigma: float) -> np.ndarray:
    """Separable 2-D Gaussian kernel, radius = ceil(3*sigma)."""
    if sigma <= 0:
        return np.ones((1, 1), dtype=np.float32)
    radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    g1 = np.exp(-(x * x) / (2 * sigma * sigma))
    g1 /= g1.sum()
    return np.outer(g1, g1).astype(np.float32)
