#!/usr/bin/env python3
"""Compare two WAV files sample by sample.

Exits 1 on a length/channel/rate mismatch or when any sample differs by more
than --atol. A length difference is a failure on its own: a dependency bump
that drops or adds a frame must not pass because the common prefix matches.

Needs numpy and scipy (scipy reads both PCM and float WAV; it is only in the
`eval` extra, so run e.g. `uv run --with scipy --with numpy scripts/assert_close_wav.py ...`).
"""

import argparse
import sys

import numpy as np
from scipy.io import wavfile

ATOL = 1e-4


def _load(path: str):
    sr, x = wavfile.read(path)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    return sr, x.astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actual")
    p.add_argument("reference")
    p.add_argument("--atol", type=float, default=ATOL)
    args = p.parse_args()

    sr_a, a = _load(args.actual)
    sr_b, b = _load(args.reference)
    if sr_a != sr_b:
        print(f"FAIL: sample rate {sr_a} != {sr_b}")
        return 1
    if a.shape != b.shape:
        print(f"FAIL: shape {a.shape} != {b.shape}")
        return 1
    err = float(np.max(np.abs(a - b))) if a.size else 0.0
    if err > args.atol:
        print(f"FAIL: max abs diff {err:.3e} > atol {args.atol:.3e}")
        return 1
    print(f"OK: max abs diff {err:.3e} <= atol {args.atol:.3e} ({a.shape[0]} samples)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
