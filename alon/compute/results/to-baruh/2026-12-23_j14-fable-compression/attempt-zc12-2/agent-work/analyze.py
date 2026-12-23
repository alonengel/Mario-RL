"""Print what happened in a scoring call (statistics of recorded games, for understanding only).

usage: analyze.py CALL [x_from x_to]     -> per game: end, and the trajectory x:height+A between x_from and x_to
"""
import json
import sys

import numpy as np

sys.path.insert(0, "work")
from scroll import scroll_of
from track import track_call
from util import load_trace

call = int(sys.argv[1])
xa, xb = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (None, None)
t = load_trace(call)
try:
    tr = dict(np.load(f"work/track_{call:03d}.npz"))
except FileNotFoundError:
    track_call(call)
    tr = dict(np.load(f"work/track_{call:03d}.npz"))
cal = np.load("work/scrollcal.npy")
s = np.maximum(scroll_of(t, tr, phase0=float(cal[0]), sign=float(cal[1])), 0.0)
np.save(f"work/scroll_{call:03d}.npy", s)
res = json.load(open(f"log/calls/{call:03d}/result.json"))
ep, x, a, rnd, r = t["episode"], t["x_before"], t["action"], t["random"], tr["row"]
A = np.isin(a, [2, 4, 5, 7, 9])
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
mx = np.array([e["max_x"] for e in res["episodes"]])
print("max_x sorted:", sorted(mx.tolist()))
for e in range(len(res["episodes"])):
    idx = np.flatnonzero(ep == e)
    info = res["episodes"][e]
    line = f"ep {e:2d} start_steps {info['start_steps']:2d} len {info['length']:4d} max_x {info['max_x']:4d} {info['end']:10s}"
    if xa is None:
        # last 14 decisions
        sel = idx[-14:]
    else:
        sel = idx[(x[idx] >= xa) & (x[idx] <= xb)]
    parts = []
    for i in sel:
        h = "--" if r[i] < 0 else str(69 - r[i])
        parts.append(f"{x[i]}:{h}{'A' if A[i] else '.'}{'*' if rnd[i] else ''}")
    print(line, "|", " ".join(parts))
