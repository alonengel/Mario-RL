"""Exploration: HUD rows, Mario pixels at camera 0, frame-to-frame scroll error curves."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from util import load_call, NAMES

res, tr = load_call(0)
ep, st, xb = tr["episode"], tr["step"], tr["x_before"]
pic = tr["picture"]

# HUD: rows with non-sky content that are constant-ish across frames
nonsky = (pic[::50] != 137).mean(axis=(0, 2))
print("fraction non-sky per row (every 50th frame):")
print(" ".join(f"{r}:{nonsky[r]:.2f}" for r in range(84)))

for e in (3, 15, 24):
    i = np.flatnonzero(ep == e)[0]
    p = pic[i]
    cx = int(round(xb[i] * 84 / 256))
    print(f"ep{e} first row x {xb[i]} col x*84/256 = {xb[i]*84/256:.1f}")
    c0, c1 = max(cx - 4, 0), min(cx + 10, 84)
    print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
    for r in range(64, 74):
        print(f"{r:3d}: " + " ".join(f"{int(p[r, c]):3d}" for c in range(c0, c1)))

S = 256 / 84


def shift_err(a, b, s_px, r0=14):
    """mean |b[:, j] - a(j + s/S)| for screen-px shift s (b = newer frame)."""
    a = a[r0:].astype(np.float32)
    b = b[r0:].astype(np.float32)
    j = np.arange(84, dtype=np.float32)
    pos = j + s_px / S
    ok = (pos >= 0) & (pos <= 83)
    pos = pos[ok]
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, 83)
    f = pos - lo
    ai = a[:, lo] * (1 - f) + a[:, hi] * f
    return np.abs(b[:, ok] - ai).mean()


m = np.flatnonzero(ep == 2)
for k in range(1, 60, 3):
    i = m[k]
    errs = [shift_err(pic[i - 1], pic[i], s) for s in range(0, 16)]
    best = int(np.argmin(errs))
    print(f"step {st[i]} x {xb[i-1]}->{xb[i]} dx {xb[i]-xb[i-1]:3d} best s {best:2d} errs " +
          " ".join(f"{e:.1f}" for e in errs))
