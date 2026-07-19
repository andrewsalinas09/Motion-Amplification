"""Download published MIT motion-magnification sample clips.

Fails gracefully with manual-download instructions if URLs have rotted.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

# Official MIT project pages host these; mirrors move over time, so treat any
# failure as "go download it by hand from the project page".
SAMPLES = {
    "baby.mp4": "https://people.csail.mit.edu/mrub/evm/video/baby.mp4",
    "guitar.mp4": "https://people.csail.mit.edu/mrub/evm/video/guitar.mp4",
    "crane_crop.mp4": "https://people.csail.mit.edu/nwadhwa/riesz-pyramid/video/crane_crop.mp4",
}
PROJECT_PAGES = [
    "https://people.csail.mit.edu/mrub/evm/",
    "https://people.csail.mit.edu/nwadhwa/riesz-pyramid/",
]


def main():
    out = Path(__file__).resolve().parent.parent / "data"
    out.mkdir(exist_ok=True)
    ok = 0
    for name, url in SAMPLES.items():
        dst = out / name
        if dst.exists() and dst.stat().st_size > 0:
            print(f"  have {name}")
            ok += 1
            continue
        try:
            print(f"  fetching {name} …", end=" ", flush=True)
            urllib.request.urlretrieve(url, dst)
            print(f"ok ({dst.stat().st_size/1e6:.1f} MB)")
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAILED ({e})")
            if dst.exists():
                dst.unlink()

    if ok < len(SAMPLES):
        print("\nSome downloads failed. Grab the clips manually from the project pages:")
        for p in PROJECT_PAGES:
            print(f"  {p}")
        print(f"and drop them into: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
