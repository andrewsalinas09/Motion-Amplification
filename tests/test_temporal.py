"""Temporal filter tests: zero-phase property and band selectivity."""
import numpy as np
import pytest

from motionmag.temporal import (
    design_fir_bandpass, temporal_bandpass, detect_flicker, notch_filter,
)

FPS = 240.0
N = 1024


def _sine(f, n=N, fps=FPS, phase=0.0):
    t = np.arange(n) / fps
    return np.sin(2 * np.pi * f * t + phase).astype(np.float32)


@pytest.mark.parametrize("mode", ["fir", "iir"])
def test_zero_phase_no_lag(mode):
    # An in-band sinusoid comes out aligned with the input (zero-phase filtfilt).
    f = 20.0
    x = _sine(f)
    y = temporal_bandpass(x, 10.0, 40.0, FPS, mode=mode)
    # Cross-correlation peak at lag 0 -> no phase lag.
    core = slice(N // 4, 3 * N // 4)
    lag = np.argmax(np.correlate(y[core], x[core], mode="same")) - (len(x[core]) // 2)
    assert abs(lag) <= 1


@pytest.mark.parametrize("mode", ["fir", "iir"])
def test_band_selectivity(mode):
    # In-band passes near unity; well out-of-band is strongly attenuated.
    inband = _sine(20.0)
    outband = _sine(90.0)
    yi = temporal_bandpass(inband, 10.0, 40.0, FPS, mode=mode)
    yo = temporal_bandpass(outband, 10.0, 40.0, FPS, mode=mode)
    core = slice(N // 4, 3 * N // 4)
    gain_in = np.std(yi[core]) / np.std(inband[core])
    gain_out = np.std(yo[core]) / np.std(outband[core])
    assert gain_in > 0.7
    assert gain_out < 0.1


def test_dc_rejected():
    # A pure DC (constant) input is almost entirely removed by the band-pass.
    dc = np.ones(N, dtype=np.float32) * 0.5
    y = temporal_bandpass(dc, 10.0, 40.0, FPS, mode="fir")
    core = slice(N // 4, 3 * N // 4)  # ignore filtfilt edge transients
    assert np.max(np.abs(y[core])) < 1e-3


def test_fir_order_from_bandwidth():
    taps = design_fir_bandpass(10.0, 40.0, FPS)
    assert taps.size % 2 == 1  # odd length (Type I)
    assert taps.size > 3


def test_detect_flicker_finds_peak():
    # 60 Hz flicker riding on broadband noise.
    rng = np.random.default_rng(0)
    sig = 0.05 * _sine(60.0) + 0.001 * rng.standard_normal(N).astype(np.float32)
    peaks = detect_flicker(sig, FPS, passband=(50.0, 70.0))
    assert peaks
    assert abs(peaks[0][0] - 60.0) < FPS / 256  # within one bin


def test_notch_removes_frequency():
    x = _sine(20.0) + _sine(60.0)
    y = notch_filter(x, [60.0], FPS, bw=4.0)
    core = slice(N // 4, 3 * N // 4)
    # 60 Hz content strongly reduced, 20 Hz mostly retained.
    def power_at(sig, f):
        S = np.fft.rfft(sig * np.hanning(len(sig)))
        fr = np.fft.rfftfreq(len(sig), 1 / FPS)
        return np.abs(S[np.argmin(np.abs(fr - f))])
    assert power_at(y, 60.0) < 0.2 * power_at(x, 60.0)
    assert power_at(y, 20.0) > 0.7 * power_at(x, 20.0)
