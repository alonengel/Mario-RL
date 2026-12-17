"""Helpers to build edited networks (numpy only, float32 kept) and report their size against base.npz."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EDITABLE = ("7.weight", "7.bias", "9.weight", "9.bias")
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]


def load(path=None):
    p = ROOT / "base.npz" if path is None else Path(path)
    with np.load(p) as z:
        return {k: z[k].copy() for k in z.files}


def save(w, path):
    base = load()
    for k, v in w.items():
        assert v.dtype == np.float32, (k, v.dtype)
        assert v.shape == base[k].shape, k
        assert np.isfinite(v).all(), k
        if k not in EDITABLE:
            assert v.tobytes() == base[k].tobytes(), f"{k} must not change"
    np.savez(path, **w)
    report(w, base)


def report(w, base=None):
    base = load() if base is None else base
    for k in EDITABLE:
        d = w[k].astype(np.float64) - base[k]
        n = int((d != 0).sum())
        if n:
            print(f"  {k}: {n} weights changed, L2 {np.sqrt((d * d).sum()):.4f}, max |d| {np.abs(d).max():.4f}")
