"""Clip load/save, PTS extraction, and colorspace conversion.

PyAV is preferred over raw OpenCV for honest per-frame PTS access (needed for the
frame-pacing jitter report) and codec control on output. All magnification math
runs on the luminance channel as float32 in [0, 1]; chroma passes through
untouched and is only recombined at write time.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import av
import numpy as np

# --- YIQ (NTSC) conversion matrices -------------------------------------------
_RGB2YIQ = np.array([
    [0.299, 0.587, 0.114],
    [0.596, -0.274, -0.322],
    [0.211, -0.523, 0.312],
], dtype=np.float64)
_YIQ2RGB = np.linalg.inv(_RGB2YIQ)


def rgb_to_yiq(rgb: np.ndarray) -> np.ndarray:
    """rgb: (..., 3) float in [0,1] -> yiq (..., 3) float."""
    return rgb @ _RGB2YIQ.T.astype(rgb.dtype)


def yiq_to_rgb(yiq: np.ndarray) -> np.ndarray:
    return yiq @ _YIQ2RGB.T.astype(yiq.dtype)


@dataclass
class Clip:
    """A fully-decoded clip held in RAM (the spec's memory model)."""
    luma: np.ndarray            # (T, H, W) float32 in [0, 1]
    chroma: np.ndarray          # (T, H, W, 2) float32 (I, Q); passthrough
    fps: float                  # true frame rate (from metadata)
    pts: np.ndarray | None      # (T,) seconds, or None if unavailable
    path: str
    rgb: np.ndarray | None = None  # (T, H, W, 3) uint8 display frames (kept from decode)

    @property
    def n_frames(self) -> int:
        return self.luma.shape[0]

    @property
    def height(self) -> int:
        return self.luma.shape[1]

    @property
    def width(self) -> int:
        return self.luma.shape[2]

    def frame_rgb(self, i: int) -> np.ndarray:
        """One display frame as uint8 RGB (H, W, 3) -- from the kept decode if available."""
        if self.rgb is not None:
            return self.rgb[i]
        yiq = np.dstack([self.luma[i], self.chroma[i]])
        rgb = np.clip(yiq_to_rgb(yiq), 0.0, 1.0)
        return (rgb * 255.0 + 0.5).astype(np.uint8)


def probe_clip(path: str) -> dict:
    """Cheap metadata read without decoding all frames."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        # Slow-mo phone captures record the true sample rate in a metadata tag
        # while presenting frames on a slower timeline. Surface it as a hint.
        cap = container.metadata.get("com.android.capture.fps")
        capture_fps = float(cap) if cap else None
        return {
            "width": stream.codec_context.width,
            "height": stream.codec_context.height,
            "fps": float(rate) if rate else None,
            "capture_fps": capture_fps,
            "n_frames": stream.frames or None,
            "codec": stream.codec_context.name,
            "duration": float(stream.duration * stream.time_base) if stream.duration else None,
        }


def load_clip(
    path: str,
    max_frames: int | None = None,
    downscale: int = 1,
    fps_override: float | None = None,
    rotate: int = 0,
    start_sec: float = 0.0,
    keep_rgb: bool = True,
    progress=None,
) -> Clip:
    """Decode a segment of a clip into RAM.

    Long clips (minutes of 1080p) must not be loaded whole -- pick a segment via
    start_sec + max_frames. Seeking to start_sec avoids decoding the pre-roll.

    downscale: integer spatial downsample factor (1 = full res).
    rotate:    display rotation in degrees (0/90/180/270).
    keep_rgb:  also keep uint8 display frames from decode (avoids re-converting).
    progress:  optional callback(done, total) for a load progress bar.
    """
    rot_k = {0: 0, 90: 1, 180: 2, 270: 3}.get(rotate % 360, 0)
    rgbs: list[np.ndarray] = []
    pts_list: list[float] = []

    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = stream.time_base
        rate = stream.average_rate or stream.guessed_rate
        fps = fps_override or (float(rate) if rate else 30.0)
        total = max_frames if max_frames is not None else (stream.frames or 0)

        if start_sec > 0:
            # Seek to the nearest keyframe at/just before start_sec, then drop
            # frames whose PTS is still before the requested start.
            container.seek(int(start_sec / tb), stream=stream, backward=True, any_frame=False)

        for frame in container.decode(stream):
            ts = float(frame.pts * tb) if frame.pts is not None else np.nan
            if start_sec > 0 and not np.isnan(ts) and ts < start_sec:
                continue
            if max_frames is not None and len(rgbs) >= max_frames:
                break
            if downscale > 1:
                # Let libswscale area-average during decode: ~4x faster than
                # converting full-res then striding, and less aliasing.
                rgb8 = frame.reformat(width=frame.width // downscale,
                                      height=frame.height // downscale,
                                      format="rgb24").to_ndarray()
            else:
                rgb8 = frame.to_ndarray(format="rgb24")
            if rot_k:
                rgb8 = np.ascontiguousarray(np.rot90(rgb8, rot_k))
            rgbs.append(rgb8)
            pts_list.append(ts)
            # Two-phase progress: decode fills 0-55%, the colorspace conversion
            # below fills 55-100%. Both are reported per-chunk so the bar always
            # moves (never freezes on one big op) and reaches 100% only when the
            # Clip is truly ready.
            if progress is not None and (len(rgbs) % 16 == 0 or len(rgbs) == total):
                pct = int(55 * len(rgbs) / total) if total else min(len(rgbs), 54)
                progress(pct, 100)

    # Colorspace conversion, chunked over frames: gives genuine progress AND
    # avoids materialising a full-clip float32 copy (which is huge at 1080p).
    n = len(rgbs)
    h, w = rgbs[0].shape[:2]
    mat = _RGB2YIQ.T.astype(np.float32)
    rgb_arr = np.empty((n, h, w, 3), np.uint8) if keep_rgb else None
    luma = np.empty((n, h, w), np.float32)
    chroma = np.empty((n, h, w, 2), np.float32)
    chunk = max(1, min(64, n))
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        block = np.stack(rgbs[s:e])               # (m, h, w, 3) uint8
        if rgb_arr is not None:
            rgb_arr[s:e] = block
        yiq = (block.astype(np.float32) / 255.0) @ mat
        luma[s:e] = yiq[..., 0]
        chroma[s:e] = yiq[..., 1:3]
        if progress is not None:
            progress(55 + int(45 * e / n), 100)

    pts = np.array(pts_list, dtype=np.float64)
    if np.any(np.isnan(pts)):
        pts = None
    if progress is not None:
        progress(100, 100)
    return Clip(luma=luma, chroma=chroma, fps=fps, pts=pts, path=path, rgb=rgb_arr)


def save_clip(
    path: str,
    frames_rgb: np.ndarray | list[np.ndarray],
    fps: float,
    crf: int = 12,
    codec: str = "libx264",
) -> None:
    """Write near-lossless RGB frames (uint8, (H,W,3)) to a video file.

    Default CRF 12 keeps the encoder from eating the magnified micro-motion.
    Use codec='ffv1' for truly lossless (larger files).
    """
    frames = list(frames_rgb)
    if not frames:
        raise ValueError("no frames to write")
    h, w = frames[0].shape[:2]
    # x264 requires even dimensions
    even = codec == "libx264"
    if even:
        h -= h % 2
        w -= w % 2

    with av.open(path, mode="w") as container:
        rate = Fraction(fps).limit_denominator(100000)
        stream = container.add_stream(codec, rate=rate)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p" if codec == "libx264" else "gbrp"
        if codec == "libx264":
            stream.options = {"crf": str(crf)}

        for fr in frames:
            fr = np.ascontiguousarray(fr[:h, :w])
            av_frame = av.VideoFrame.from_ndarray(fr, format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
