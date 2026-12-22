"""The first decisions of every episode: where is Mario after the random start, is the network awake?"""
import sys

import numpy as np

from feat import labels
from lib import ACT, load

res, t = load(sys.argv[1] if len(sys.argv) > 1 else 0)
L = labels(t)
h, q = t["hidden"], t["q"]
non = (h > 0.05).sum(1)
for r in res["episodes"]:
    m = np.flatnonzero(t["episode"] == r["episode"])[:10]
    s = " ".join(f"[x{t['x_before'][j]} c{L['col'][j]} on{non[j]} {ACT[t['action'][j]]}{'*' if t['random'][j] else ''}]" for j in m)
    print(f"ep {r['episode']:2d} k={r['start_steps']:2d}: {s}")
