"""Spatial (7x7) map of the input to hidden units: sum over channels of W7[h, c*49+pos] * feat[c*49+pos].
python spatial.py UNITS EP:STEP [EP:STEP ...]"""
import sys

import numpy as np

from common import load

d = load(feat=True)
w = d["w"]
W7, b7 = w["7.weight"], w["7.bias"]
units = [int(u) for u in sys.argv[1].split(",")]
for spec in sys.argv[2:]:
    e, s = map(int, spec.split(":"))
    i = np.flatnonzero((d["ep"] == e) & (d["step"] == s))[0]
    f = d["feat"][i].astype(np.float32)
    print(f"=== ep {e} step {s} x {d['x'][i]} act {d['act'][i]} maxQ {d['q'][i].max():.1f}")
    for h in units:
        contrib = (W7[h] * f).reshape(64, 7, 7).sum(0)
        pre = (W7[h] * f).sum() + b7[h]
        print(f" unit {h}: pre-act {pre:.2f} (bias {b7[h]:.2f}), hidden {d['H'][i, h]:.2f}")
        for r in range(7):
            print("   " + " ".join(f"{v:6.2f}" for v in contrib[r]))
