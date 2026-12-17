"""Distribution of chosen conv features over the state sets used for the edge-press design.
python feat_sets.py F [F ...]"""
import sys
from pathlib import Path

import numpy as np

from common import feats, trace

HERE = Path(__file__).resolve().parent
FE = [int(a) for a in sys.argv[1:]]
D = np.load(HERE / "data.npz")
Fs = {c: feats(c)[0] for c in (0, 1, 2)}
F = np.stack([Fs[c][i] for c, i in zip(D["call"], D["tidx"])])
x, feet = D["x"], D["feet"]
ahead = np.where(x < 1140, 1104 - x, 1376 - x)
pit = np.where(x < 1140, 1, 2)
G = (feet >= 71) & (feet <= 73)
A = feet <= 68
sets = {
    "WANT p1 (G, ahead 0-15)": G & (ahead > 0) & (ahead <= 15) & (pit == 1),
    "WANT p2 (G, ahead 0-15)": G & (ahead > 0) & (ahead <= 15) & (pit == 2),
    "G ahead 15-30": G & (ahead > 15) & (ahead <= 30),
    "G ahead 30-60": G & (ahead > 30) & (ahead <= 60),
    "G ahead 60-130": G & (ahead > 60) & (ahead <= 130),
    "G past edge (<=0)": G & (ahead <= 0) & (ahead > -60),
    "AIR ahead 0-30": A & (ahead > 0) & (ahead <= 30),
    "AIR ahead 30-60": A & (ahead > 30) & (ahead <= 60),
    "AIR over pit (-48..0]": A & (ahead > -48) & (ahead <= 0),
}
allF = np.concatenate([Fs[c] for c in (0, 1, 2)])
allX = np.concatenate([trace(c)["x_before"] for c in (0, 1, 2)])
for f in FE:
    print(f"f{f} (c{f // 49} r{(f % 49) // 7} c{f % 7})")
    for nm, m in sets.items():
        v = F[m, f]
        if len(v):
            print(f"   {nm:26s} n={len(v):3d} min {v.min():5.2f} p10 {np.percentile(v, 10):5.2f} med {np.median(v):5.2f} p90 {np.percentile(v, 90):5.2f} max {v.max():5.2f}")
    for lo, hi in ((0, 250), (250, 450), (450, 650), (650, 950), (1150, 1320), (1440, 2000)):
        m = (allX >= lo) & (allX < hi)
        v = allF[m, f]
        print(f"   ALL x {lo:4d}-{hi:4d}            n={m.sum():5d} p50 {np.median(v):5.2f} p99 {np.percentile(v, 99):5.2f} p99.9 {np.percentile(v, 99.9):5.2f} max {v.max():5.2f}")
