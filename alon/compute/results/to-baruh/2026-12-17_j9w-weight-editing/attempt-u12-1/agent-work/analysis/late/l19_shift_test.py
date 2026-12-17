"""Sensitivity of the k1 hold decision to a small horizontal shift of the whole observation (a stand-in for a different
camera scroll phase): every frame is shifted by s picture columns (s = -1, 0, +1; the edge column is repeated) and
also by half a column (linear interpolation). Prints a_pref and RA-RB / RAB-RB for each shift (try1, exact forward).
Usage: python work/analysis/late/l19_shift_test.py"""
import numpy as np
from latelib import load, load_weights, qh, obs_for, ROOT, A_ACT, NONA_ACT

w1 = load_weights(ROOT / "work" / "try1.npz")
CASES = [(1, 9, 131, "D"), (1, 10, 225, "D"), (1, 13, 125, "D"), (0, 9, 134, "D"),
         (1, 3, 200, "P"), (1, 5, 296, "P"), (1, 24, 300, "P")]


def shift(o, s):
    """shift content right by s columns (float allowed), edge-padded, linear interpolation."""
    o = o.astype(np.float64)
    cols = np.arange(84) - s
    lo = np.clip(np.floor(cols).astype(int), 0, 83)
    hi = np.clip(lo + 1, 0, 83)
    f = cols - np.floor(cols)
    out = o[..., lo] * (1 - f) + o[..., hi] * f
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


shifts = [-1.0, -0.5, 0.0, 0.5, 1.0]
print("case          " + " ".join(f"{'shift ' + str(s):>22s}" for s in shifts))
for call, e, s0, oc in CASES:
    res, tr, z = load(call)
    i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s0))[0])
    o = obs_for(tr, np.array([i]))[0]
    batch = np.stack([shift(o, s) for s in shifts])
    q, h = qh(w1, batch)
    ap = q[:, A_ACT].max(1) - q[:, NONA_ACT].max(1)
    print(f"{oc} c{call}e{e:<2d}s{s0}: " + " ".join(f"aP{a:+6.2f} RA-RB{qq[2]-qq[3]:+6.2f}" for a, qq in zip(ap, q)))
