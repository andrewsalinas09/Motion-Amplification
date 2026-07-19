# Phase-Based Video Motion Magnification — Python Prototype Spec

## Purpose

Desktop prototype of a phase-based (Riesz pyramid) video motion magnification pipeline. This is the reference implementation and algorithm validation stage for an eventual Android app (C++ core + Kotlin shell). The prototype must prioritize **quantitative correctness and interpretability** over speed — every intermediate representation is a measurement, not just a rendering step. Speed is a non-goal beyond "doesn't take hours"; the target machine (14700F, 96 GB RAM, RTX 4070 Ti Super, NVMe) removes most constraints.

Design philosophy: this is an **instrument**, not a filter. The phase signal at each pixel is vibration data. The app's differentiating feature is a spectrum probe (click a pixel → see its phase spectrum → select a band → re-magnify), so the pipeline must expose clean access to per-pixel phase time series.

## Non-goals (v1)

- Real-time / streaming processing (offline whole-clip is fine and preferred)
- Learning-based magnification (may be added later as a cosmetic mode; do not build now)
- Camera ego-motion compensation (footage is tripod-only by assumption)
- Color motion magnification (Eulerian color/pulse amplification is a different pipeline)

---

## Algorithm: Riesz Pyramid Phase-Based Magnification

Implement per Wadhwa, Rubinstein, Durand, Freeman — "Riesz Pyramids for Fast Phase-Based Video Magnification" (ICCP 2014) and its technical report. This is the primary reference. The classic complex steerable pyramid version (SIGGRAPH 2013) is the fallback comparison, not the main path.

### Pipeline overview

For each frame (luminance channel only; chroma passes through untouched):

1. **Laplacian-like pyramid decomposition.** Use the non-octave (or standard octave) Laplacian pyramid described in the Riesz pyramid tech report. The Wadhwa tech report specifies particular lowpass/highpass filter taps designed for this application (better frequency isolation than a naive Burt–Adelson pyramid); implement those taps, not `cv2.pyrDown` defaults. Keep the residual lowpass and residual highpass levels unmodified.
2. **Riesz transform** of each band-pass level: approximate with the two 3-tap derivative-like filters from the tech report, `[0.5, 0, -0.5]` applied horizontally (R1) and vertically (R2). Each level becomes a monogenic signal `(I, R1, R2)`.
3. **Quaternionic phase extraction.** For each pixel of each level:
   - amplitude `A = sqrt(I² + R1² + R2²)`
   - phase `φ = atan2(sqrt(R1² + R2²), I)`
   - orientation `θ = atan2(R2, R1)`
   - Work with the pair `(φ cos θ, φ sin θ)` to avoid orientation wrap issues, per the paper. Store these two channels (plus amplitude) per level per frame.
4. **Phase unwrapping in time.** Phase differences between consecutive frames must be unwrapped (motions are small so per-frame phase deltas ≪ π; unwrap on the delta, accumulate). Follow the tech report's recommended approach of filtering phase *differences* if it simplifies correctness.
5. **Temporal bandpass filtering** of the phase signals (see Temporal Filtering below).
6. **Amplitude-weighted spatial smoothing** of the filtered phase: Gaussian blur of `(A·φ_filtered)` divided by Gaussian blur of `A`, with kernel σ proportional to the level's scale (default σ = 2 px at each level's native resolution, configurable). This is the single biggest quality lever; low-amplitude (textureless) regions have meaningless phase and must not contribute.
7. **Magnification:** multiply the filtered, smoothed phase by amplification factor α, then phase-shift the original monogenic signal by the amplified phase (quaternion rotation per the paper — do not simply scale-and-resynthesize).
8. **Pyramid collapse** back to the luminance image; recombine with untouched chroma; write output frame.

### Temporal filtering

- **Primary mode: zero-phase FIR bandpass** over the full clip in one shot (`scipy.signal.filtfilt` or explicit forward-backward on a designed FIR). With 96 GB RAM, hold the entire pyramid's phase channels for the whole clip in memory (float32; downcast storage to float16 only if measured RAM pressure requires it, and never filter in float16). No tiling, no streaming — do the simple correct thing.
- Filter design: windowed-sinc FIR, order chosen from bandwidth (rule of thumb: transition width ≈ passband width / 2; expose order as a parameter). Also implement a 2nd-order IIR (Butterworth biquad) mode behind the same interface — this is the mode that will ship on the phone, so the prototype must be able to A/B FIR-vs-IIR output quality.
- Band selection is user-specified in Hz (`f_lo`, `f_hi`) given the clip's true frame rate.
- **DC and drift handling:** the passband must exclude DC; document that `f_lo = 0` is invalid.

### Default parameters (make all configurable via config object / CLI)

| Parameter | Default | Notes |
|---|---|---|
| α (amplification) | 20 | typical useful range 5–100 |
| pyramid levels | until min dimension < 16 px | |
| σ_spatial (phase smoothing) | 2.0 px per level | 0 disables |
| temporal filter | FIR filtfilt | IIR biquad selectable |
| chroma handling | passthrough | YIQ or YCbCr; pick one and document |
| attenuate residual highpass | yes | avoids amplifying pure noise level |

### Known failure modes to handle explicitly

- **Lighting flicker (100/120 Hz mains, LED PWM):** at 240 fps this lands in-band and magnifies into global strobing. Implement an optional pre-analysis step: compute the global mean-luminance spectrum of the clip and warn if strong narrowband peaks exist inside the user's chosen passband; offer automatic notch (narrow band-stop applied to the phase signals) at detected flicker frequencies.
- **Frame pacing jitter:** consumer HFR capture may have non-uniform frame intervals. If the input container carries per-frame PTS (extract via PyAV/ffprobe), compute inter-frame interval statistics and report jitter (σ of Δt, max deviation). If jitter > ~1% of frame period, warn that spectral peaks will smear and report the effective sample-rate uncertainty. (Resampling to a uniform grid is a stretch goal — report first, correct later.)
- **Saturation/clipping:** phase is meaningless in blown-out regions; the amplitude weighting mostly handles this, but note it in docs.
- **Large motions in-band:** phase-based magnification assumes small motion; large genuine motion produces artifacts. Out of scope to fix; document.

---

## Project structure

```
motionmag/
├── pyproject.toml
├── README.md
├── motionmag/
│   ├── __init__.py
│   ├── io.py            # clip load/save, PTS extraction, colorspace convert
│   ├── pyramid.py       # Laplacian pyramid build/collapse (tech-report taps)
│   ├── riesz.py         # Riesz transform, quaternionic phase, phase shift
│   ├── temporal.py      # FIR/IIR bandpass, flicker detection/notch
│   ├── magnify.py       # top-level pipeline orchestration
│   ├── probe.py         # per-pixel phase time-series extraction + FFT
│   ├── config.py        # dataclass of all parameters
│   └── gpu.py           # optional torch/CuPy accelerated convolutions
├── viewer/
│   └── app.py           # interactive spectrum-probe viewer
├── tests/
│   ├── test_pyramid.py
│   ├── test_riesz.py
│   ├── test_temporal.py
│   └── test_synthetic.py
├── scripts/
│   ├── magnify_cli.py   # CLI: input clip + params → output clip
│   └── fetch_samples.py # download MIT reference clips
└── data/                # reference clips (gitignored), synthetic fixtures
```

## Implementation notes

- **Language/stack:** Python 3.11+, NumPy, SciPy, PyAV (preferred over raw OpenCV for PTS access and codec control), OpenCV allowed for colorspace/resize utilities, PyTorch (CUDA) as the optional acceleration path in `gpu.py`. Keep the NumPy path canonical; the torch path must produce numerically matching output (tolerance test).
- **Memory model:** load full clip → full pyramid phase tensors in RAM. For 1080p/240fps/10s expect roughly 40–60 GB peak in float32; this is acceptable on the target machine. Print an upfront memory estimate from clip dimensions before committing, and hard-fail with a clear message (suggesting spatial downscale or clip trim) if the estimate exceeds ~80 GB.
- **Video output:** lossless or near-lossless intermediate (FFV1 or libx264 CRF ≤ 12) — do not let the encoder eat the magnified micro-motion. Output side-by-side (original | magnified) mode as an option.
- **Determinism:** identical input + config → bitwise-identical phase tensors (document any FFT nondeterminism if torch path used).
- **All math on luminance as float32 in [0,1].**

## The spectrum probe (`probe.py` + `viewer/app.py`)

This is the product-defining feature; treat it as first-class, not a debug tool.

- `probe.py`: given the cached pyramid phase tensors, extract the temporal phase signal at an (x, y, level) — including projecting the pixel to each level's resolution — and return the signal plus its one-sided amplitude spectrum (rFFT, Hann window, detrended). Also support a small neighborhood average (amplitude-weighted) rather than a single pixel.
- Viewer: simplest robust option — a local web viewer (FastAPI + static JS, or Plotly Dash) or Qt. Requirements:
  1. Show a frame of the loaded clip; click any pixel.
  2. Plot that pixel's phase spectrum (Hz on x-axis using true frame rate).
  3. Drag-select a frequency band on the spectrum → triggers re-magnification with that passband → updates a preview loop (a short segment is fine).
  4. Display detected flicker peaks and frame-pacing jitter stats in the UI.
- Cache the pyramid decomposition to disk (e.g., zarr or raw .npy memmap on the NVMe) so band changes only redo temporal filter + collapse, not decomposition. Decomposition is the expensive step; filtering + collapse should feel interactive (a few seconds).

## Validation plan (build in this order)

**Phase 0 — synthetic ground truth (`test_synthetic.py`):**
Render a synthetic clip: a Gaussian blob or bar oscillating sinusoidally with sub-pixel amplitude (e.g., 0.05 px at 3 Hz, 30 fps, plus a second component at 7 Hz). Verify:
- probe spectrum shows peaks at exactly 3 and 7 Hz;
- after magnification with α and a band around 3 Hz, measured displacement of the blob (centroid tracking) ≈ (1+α) × input amplitude within 10%;
- the 7 Hz component is NOT amplified when out of band (< 5% leakage).
This is the acceptance test for the whole pipeline. Do not proceed to real footage until it passes.

**Phase 1 — MIT reference clips:**
Fetch the published sample videos from the MIT motion magnification project pages (crane, guitar, baby, etc. — `fetch_samples.py` should download from the official project URLs and fail gracefully with manual-download instructions if URLs have rotted). Reproduce published results qualitatively: guitar strings at their known fundamentals (low E ≈ 82.4 Hz needs the high-fps guitar clip), crane sway, etc. Compare against the published output videos side by side.

**Phase 2 — probe viewer** working end-to-end on those clips.

**Phase 3 — real 240 fps phone footage** (provided by the user later): run the jitter report, flicker detection, and validate a known vibration source against its true frequency. Nothing to implement here beyond making sure the pipeline ingests the phone's HEVC HFR files correctly (PyAV) and honors true fps from metadata rather than assuming 240.0.

**Unit-level tests:**
- Pyramid perfect reconstruction: build + collapse with no modification → PSNR > 50 dB vs input.
- Riesz phase of a translated impulse/edge: phase shift proportional to sub-pixel translation (validates the core measurement).
- filtfilt zero-phase property: filtered pure sinusoid in-band has zero phase lag.
- torch path matches NumPy path within 1e-4 relative tolerance.

## CLI examples (target UX)

```bash
# basic magnification
python scripts/magnify_cli.py input.mp4 -o out.mp4 --flo 20 --fhi 60 --alpha 25

# analysis only: jitter + flicker report + dominant-motion spectrum summary
python scripts/magnify_cli.py input.mp4 --analyze

# launch interactive probe viewer
python viewer/app.py input.mp4
```

## Milestone order for implementation

1. `io.py` + `pyramid.py` with perfect-reconstruction test passing.
2. `riesz.py` with sub-pixel translation test passing.
3. `temporal.py` (FIR path) + `magnify.py`; Phase 0 synthetic acceptance test passing.
4. `fetch_samples.py` + Phase 1 qualitative validation.
5. `probe.py` + cached decomposition + viewer.
6. IIR mode, flicker detect/notch, jitter report, GPU path.

Keep commits at milestone granularity. Each milestone must leave the repo in a state where `pytest` passes.

## Future (do not build, but do not preclude)

- C++ port of `pyramid.py`/`riesz.py`/`temporal.py` (IIR streaming mode) for Android — keep these modules free of Python-only cleverness in their math so the port is mechanical.
- Learning-based "pretty mode" using published real-time VMM checkpoints.
- Strobed-illumination aliasing mode (external PLL strobe source) for >Nyquist vibration — reserve a `sample_rate_override` / effective-frequency-mapping hook in the probe's Hz axis math.
