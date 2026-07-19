"""CLI: magnify a clip, or run an analysis-only report.

    python scripts/magnify_cli.py input.mp4 -o out.mp4 --flo 20 --fhi 60 --alpha 25
    python scripts/magnify_cli.py input.mp4 --analyze
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from motionmag import io  # noqa: E402
from motionmag.config import MagnifyConfig  # noqa: E402
from motionmag.magnify import decompose, magnify_luma  # noqa: E402
from motionmag.temporal import detect_flicker, pacing_stats  # noqa: E402


def _bar(label):
    state = {"last": -1}
    def cb(done, total):
        n = int(30 * done / total)
        if n == state["last"] and done != total:
            return  # only redraw when the bar advances
        state["last"] = n
        print(f"\r{label} [{'#' * n}{'.' * (30 - n)}] {done}/{total}", end="", flush=True)
        if done == total:
            print()
    return cb


def estimate_ram_gb(n_frames, h, w):
    # ~5 full-res-equivalent float32 arrays per frame across the pyramid (4/3 factor).
    per_frame = (4 / 3) * h * w * 4 * 5
    return per_frame * n_frames / 1e9


def analyze(clip: io.Clip, cfg: MagnifyConfig):
    print(f"clip: {clip.width}x{clip.height}  {clip.n_frames} frames  fps={clip.fps:.3f}")
    if clip.pts is not None and len(clip.pts) > 2:
        ps = pacing_stats(clip.pts)
        print(f"frame pacing: effective fps={ps['effective_fps']:.3f} "
              f"(period {ps['nominal_dt']*1000:.3f} ms)")
        print(f"  robust jitter={ps['jitter_frac']:.2%} of period  "
              f"max deviation={ps['max_dev']*1000:.1f} ms  gaps={ps['n_gaps']}")
        if abs(ps['effective_fps'] - clip.fps) / clip.fps > 0.01:
            print(f"  NOTE: container avg fps={clip.fps:.3f} differs from PTS-derived "
                  f"{ps['effective_fps']:.3f}; consider --fps {ps['effective_fps']:.3f}")
        if ps['n_gaps']:
            print(f"  {ps['n_gaps']} large gap(s) at frame index {ps['gap_indices'][:5]} "
                  f"(likely capture pauses / poster frame)")
        if ps['jitter_frac'] > 0.01:
            print("  WARNING: >1% steady-state jitter -> spectral peaks will smear.")
    else:
        print("frame pacing: no per-frame PTS available")

    mean_luma = clip.luma.reshape(clip.n_frames, -1).mean(axis=1)
    peaks = detect_flicker(mean_luma, clip.fps)
    if peaks:
        print("global luminance spectral peaks (possible flicker):")
        for f, prom in peaks[:5]:
            inband = cfg.f_lo <= f <= cfg.f_hi
            print(f"  {f:6.2f} Hz  prominence x{prom:.0f}{'  <-- IN PASSBAND' if inband else ''}")
    else:
        print("no strong narrowband luminance peaks detected")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--flo", type=float, default=0.5)
    ap.add_argument("--fhi", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--sigma", type=float, default=2.0, help="spatial phase-smoothing sigma (px)")
    ap.add_argument("--filter", choices=["fir", "iir"], default="fir")
    ap.add_argument("--min-size", type=int, default=16)
    ap.add_argument("--downscale", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--fps", type=float, default=None, help="override true fps")
    ap.add_argument("--analyze", action="store_true", help="report only, no magnification")
    ap.add_argument("--side-by-side", action="store_true")
    args = ap.parse_args()

    meta = io.probe_clip(args.input)
    n = args.max_frames or meta["n_frames"] or 0
    h = (meta["height"] or 0) // args.downscale
    w = (meta["width"] or 0) // args.downscale
    if n and h and w:
        print(f"estimated peak RAM ~ {estimate_ram_gb(n, h, w):.1f} GB")
        if estimate_ram_gb(n, h, w) > 80:
            print("ABORT: estimate exceeds ~80 GB. Downscale (--downscale) or trim (--max-frames).")
            return 1

    print("loading clip...")
    clip = io.load_clip(args.input, max_frames=args.max_frames,
                        downscale=args.downscale, fps_override=args.fps)

    cfg = MagnifyConfig(f_lo=args.flo, f_hi=args.fhi, fps=clip.fps, alpha=args.alpha,
                        sigma_spatial=args.sigma, temporal_filter=args.filter,
                        min_size=args.min_size)

    if args.analyze:
        analyze(clip, cfg)
        return 0

    cfg.validate()
    analyze(clip, cfg)
    t0 = time.time()
    print("decomposing...")
    decomp = decompose(clip.luma, fps=clip.fps, min_size=cfg.min_size, progress=_bar("decompose"))
    print(f"  {decomp.n_bands} band levels, done in {time.time()-t0:.1f}s")
    print("magnifying...")
    luma_out = magnify_luma(decomp, cfg, progress=_bar("magnify  "))

    frames = []
    for t in range(clip.n_frames):
        yiq = np.dstack([luma_out[t], clip.chroma[t]])
        rgb = np.clip(io.yiq_to_rgb(yiq), 0, 1)
        out = (rgb * 255 + 0.5).astype(np.uint8)
        if args.side_by_side:
            out = np.concatenate([clip.frame_rgb(t), out], axis=1)
        frames.append(out)

    out_path = args.output or str(Path(args.input).with_suffix("").as_posix() + "_magnified.mp4")
    print(f"writing {out_path} ...")
    io.save_clip(out_path, frames, fps=clip.fps)
    print(f"done in {time.time()-t0:.1f}s total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
