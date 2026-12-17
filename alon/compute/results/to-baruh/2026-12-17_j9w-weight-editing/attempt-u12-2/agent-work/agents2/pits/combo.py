"""Evaluate a hand-designed linear combination of conv features as a detector (no fitting: weights given).
python combo.py "145:1,1213:1,430:-1" [T]
Prints the score distribution in the pit-approach sets and everywhere else, and lists every state with score > T
outside the WANT set (with x, call, ep, step, tracker phase)."""
import sys
from pathlib import Path

import numpy as np

from common import SHORT, feats, trace

HERE = Path(__file__).resolve().parent
spec = [(int(a.split(":")[0]), float(a.split(":")[1])) for a in sys.argv[1].split(",")]
T = float(sys.argv[2]) if len(sys.argv) > 2 else None
D = np.load(HERE / "data.npz")
Fs = {c: feats(c)[0] for c in (0, 1, 2)}
Ts = {c: trace(c) for c in (0, 1, 2)}


def score(Fm):
    return sum(w * Fm[:, f] for f, w in spec)


F = np.stack([Fs[c][i] for c, i in zip(D["call"], D["tidx"])])
s = score(F)
x, feet = D["x"], D["feet"]
ahead = np.where(x < 1140, 1104 - x, 1376 - x)
G = (feet >= 71) & (feet <= 73)
A = feet <= 68
sets = {
    "WANT p1": G & (ahead > 0) & (ahead <= 15) & (x < 1140),
    "WANT p2": G & (ahead > 0) & (ahead <= 15) & (x >= 1140),
    "G 15-30": G & (ahead > 15) & (ahead <= 30),
    "G 30-130": G & (ahead > 30) & (ahead <= 130),
    "G past": G & (ahead <= 0) & (ahead > -60),
    "AIR 0-30": A & (ahead > 0) & (ahead <= 30),
    "AIR 30-60": A & (ahead > 30) & (ahead <= 60),
    "AIR over": A & (ahead > -48) & (ahead <= 0),
}
for nm, m in sets.items():
    v = s[m]
    print(f"{nm:9s} n={len(v):3d} min {v.min():6.2f} p10 {np.percentile(v, 10):6.2f} med {np.median(v):6.2f} p90 {np.percentile(v, 90):6.2f} max {v.max():6.2f}")
for c in (0, 1, 2):
    sc = score(Fs[c])
    xx = Ts[c]["x_before"]
    for lo, hi in ((0, 250), (250, 450), (450, 650), (650, 950), (950, 1150), (1150, 1320), (1320, 1440), (1440, 2000)):
        m = (xx >= lo) & (xx < hi)
        if m.sum():
            print(f"  call {c} x {lo:4d}-{hi:4d} n={m.sum():5d} p99 {np.percentile(sc[m], 99):6.2f} max {sc[m].max():6.2f}")
if T is not None:
    print(f"states with score > {T} outside WANT:")
    want_keys = set()
    for k in np.flatnonzero(sets["WANT p1"] | sets["WANT p2"]):
        want_keys.add((D["call"][k], D["tidx"][k]))
    lab = {(D["call"][k], D["tidx"][k]): k for k in range(len(x))}
    n = 0
    for c in (0, 1, 2):
        sc = score(Fs[c])
        t = Ts[c]
        for i in np.flatnonzero(sc > T):
            if (c, i) in want_keys:
                continue
            k = lab.get((c, i))
            extra = ""
            if k is not None:
                extra = f" ahead {ahead[k]:4d} feet {feet[k]:.0f}"
            n += 1
            if n <= 60:
                print(f"   c{c} e{t['episode'][i]:2d} s{t['step'][i]:4d} x {t['x_before'][i]:4d} {SHORT[t['action'][i]]:3s} score {sc[i]:5.2f}{extra}")
    print("total", n)
