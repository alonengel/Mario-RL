"""Evaluate the gate value g = z37 - c*(f781 + f2692 + f2693) over all recorded states (s2 pre-activations).
python gate_eval.py C   -> distribution by region and values at the critical states."""
import sys
from pathlib import Path

import numpy as np

from common import feats, net, pre, trace

HERE = Path(__file__).resolve().parent
C = float(sys.argv[1])
w = net("s2")
G, X, ST, EP = {}, {}, {}, {}
for c in (0, 1, 2):
    f, ex, _ = feats(c)
    z37 = pre(w, f)[:, 37]
    G[c] = z37 - C * (f[:, 781] + f[:, 2692] + f[:, 2693])
    t = trace(c)
    X[c], ST[c], EP[c] = t["x_before"], t["step"], t["episode"]
allg = np.concatenate([G[c] for c in (0, 1, 2)])
allx = np.concatenate([X[c] for c in (0, 1, 2)])
for lo, hi in ((0, 250), (250, 450), (450, 650), (650, 950), (950, 1060), (1060, 1140), (1140, 1300), (1300, 1430), (1430, 2000)):
    m = (allx >= lo) & (allx < hi)
    v = allg[m]
    print(f"x {lo:4d}-{hi:4d} n={m.sum():5d} p50 {np.median(v):6.2f} p90 {np.percentile(v, 90):6.2f} p99 {np.percentile(v, 99):6.2f} max {v.max():6.2f}")
CRIT = [("want", 1, 18, 175), ("want", 2, 8, 139), ("want", 2, 8, 140), ("want", 1, 10, 200), ("want", 1, 22, 204),
        ("want", 1, 22, 202), ("want", 1, 22, 201), ("NOT", 0, 17, 344), ("NOT", 0, 17, 343), ("NOT", 1, 10, 199),
        ("dies", 2, 11, 401)]
for tag, c, e, s in CRIT:
    i = np.flatnonzero((EP[c] == e) & (ST[c] == s))[0]
    print(f"{tag:5s} c{c}e{e:02d}s{s}: g = {G[c][i]:6.2f}")
