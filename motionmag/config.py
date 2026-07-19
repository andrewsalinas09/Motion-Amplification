"""All tunable parameters for the magnification pipeline in one dataclass.

Keep this the single source of truth for defaults so the CLI, the GUI, and the
tests all speak the same language. Values here mirror the spec's default table.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal

TemporalFilter = Literal["fir", "iir"]
ChromaSpace = Literal["yiq", "ycbcr"]


@dataclass
class MagnifyConfig:
    # --- temporal band (Hz, relative to the clip's true frame rate) ---
    f_lo: float = 0.5            # passband low edge; f_lo <= 0 is INVALID (DC excluded)
    f_hi: float = 3.0           # passband high edge
    fps: float | None = None    # overridden by clip metadata at load time

    # --- magnification ---
    alpha: float = 20.0         # amplification factor; useful range ~5-100

    # --- pyramid ---
    min_size: int = 16          # stop building levels when min(dim) < this
    max_levels: int | None = None  # hard cap on level count (None -> until min_size)

    # --- spatial phase smoothing (the biggest quality lever) ---
    sigma_spatial: float = 2.0  # Gaussian sigma in px at each level's native res; 0 disables

    # --- temporal filtering ---
    temporal_filter: TemporalFilter = "fir"
    fir_order: int | None = None   # None -> derive from bandwidth (transition ~ passband/2)
    iir_order: int = 2             # Butterworth order for the IIR mode

    # --- residual handling ---
    attenuate_residual_highpass: bool = True  # avoid amplifying pure sensor noise

    # --- colorspace ---
    chroma: ChromaSpace = "yiq"

    # --- flicker notch (optional pre-analysis) ---
    notch_flicker: bool = False
    notch_bw: float = 0.5       # Hz half-width of any auto notch

    # --- compute ---
    backend: Literal["numpy", "torch"] = "numpy"
    dtype: Literal["float32", "float16"] = "float32"  # storage; math always >=float32

    def validate(self) -> None:
        if self.f_lo <= 0:
            raise ValueError("f_lo must be > 0 Hz (DC is excluded from the passband)")
        if self.f_hi <= self.f_lo:
            raise ValueError("f_hi must be greater than f_lo")
        if self.fps is not None and self.f_hi >= self.fps / 2:
            raise ValueError(
                f"f_hi ({self.f_hi} Hz) must be below Nyquist ({self.fps / 2:.3f} Hz)"
            )
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0")
        if self.sigma_spatial < 0:
            raise ValueError("sigma_spatial must be >= 0")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MagnifyConfig":
        known = {f for f in cls.__dataclass_fields__}  # noqa
        return cls(**{k: v for k, v in d.items() if k in known})
