"""Spectrum probe + decomposition cache tests."""
import numpy as np
import pytest

from motionmag.magnify import decompose, save_decomposition, load_decomposition
from motionmag.probe import probe_point, dominant_frequency, phase_spectrum

FPS = 30.0
T = 150


def _blob_clip(A3=0.15, A7=0.15, f3=3.0, f7=7.0, sigma=10.0, N=128):
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    out = np.empty((T, N, N), np.float32)
    for t in range(T):
        ts = t / FPS
        cx = N / 2 + A3 * np.sin(2 * np.pi * f3 * ts) + A7 * np.sin(2 * np.pi * f7 * ts)
        out[t] = np.exp(-((xx - cx) ** 2 + (yy - N / 2) ** 2) / (2 * sigma ** 2))
    return out


@pytest.fixture(scope="module")
def decomp():
    return decompose(_blob_clip(), fps=FPS, min_size=4)


def test_probe_spectrum_peaks_at_input_frequencies(decomp):
    # Probe on the moving blob edge (x offset from centre) where amplitude is high.
    res = probe_point(decomp, x=76, y=64, radius=2)
    a3 = res.amplitude[np.argmin(np.abs(res.freqs - 3.0))]
    a7 = res.amplitude[np.argmin(np.abs(res.freqs - 7.0))]
    a5 = res.amplitude[np.argmin(np.abs(res.freqs - 5.0))]  # no motion here
    assert a3 > 4 * a5
    assert a7 > 4 * a5


def test_probe_dominant_frequency_in_band(decomp):
    res = probe_point(decomp, x=76, y=64, radius=2)
    # Restricting to [2,4] Hz should return ~3 Hz.
    assert abs(dominant_frequency(res, 2.0, 4.0) - 3.0) < 0.5


def test_probe_auto_level_selects_a_band(decomp):
    res = probe_point(decomp, x=76, y=64)
    assert 0 <= res.level < decomp.n_bands
    # The auto-selected level should be the argmax of the per-level amplitudes.
    assert res.level == int(np.argmax(res.level_amplitudes))


def test_phase_spectrum_amplitude_calibration():
    # A pure sinusoid of amplitude A -> spectral peak ~A.
    t = np.arange(512) / FPS
    A, f = 0.7, 4.0
    sig = A * np.sin(2 * np.pi * f * t)
    freqs, amp = phase_spectrum(sig, FPS)
    assert abs(amp.max() - A) < 0.05
    assert abs(freqs[np.argmax(amp)] - f) < 0.2


def test_cache_roundtrip(decomp, tmp_path):
    save_decomposition(decomp, str(tmp_path / "cache"))
    reloaded = load_decomposition(str(tmp_path / "cache"), mmap=True)
    assert reloaded.n_bands == decomp.n_bands
    assert reloaded.n_frames == decomp.n_frames
    assert reloaded.level_shapes == decomp.level_shapes
    for k in range(decomp.n_bands):
        assert np.array_equal(np.asarray(reloaded.phase_cos[k]), decomp.phase_cos[k])
    r0 = probe_point(decomp, 76, 64, radius=2)
    r1 = probe_point(reloaded, 76, 64, radius=2)
    assert np.allclose(r0.amplitude, r1.amplitude, atol=1e-5)
