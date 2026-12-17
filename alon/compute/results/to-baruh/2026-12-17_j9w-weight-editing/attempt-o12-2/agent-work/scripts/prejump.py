"""Last A-press (after a non-A action) before x reaches X, and how long A stayed held: python prejump.py CALLDIR X"""
import json
import sys

import numpy as np

HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
d, X = sys.argv[1], int(sys.argv[2])
t = np.load(f"{d}/trace.npz")
res = json.load(open(f"{d}/result.json"))
for r in res["episodes"]:
    e = r["episode"]
    rows = np.flatnonzero(t["episode"] == e)
    xs, acts = t["x_before"][rows], t["action"][rows]
    k_end = np.flatnonzero(xs >= X)
    if not len(k_end):
        continue
    k_end = k_end[0]
    presses = [k for k in range(1, k_end) if HAS_A[acts[k]] and not HAS_A[acts[k - 1]]]
    if not presses:
        print(f"ep {e:2d} max {r['max_x']:5d}: no press before x {X}")
        continue
    k = presses[-1]
    hold = 0
    while k + hold < len(acts) and HAS_A[acts[k + hold]]:
        hold += 1
    print(f"ep {e:2d} max {r['max_x']:5d} {'DIED' if r['max_x'] < 330 else '    '}: last press x {xs[k]:4d} held {hold:2d} decisions "
          f"(until x {xs[min(k + hold, len(xs) - 1)]:4d}); first press at/after x {X}: "
          f"{next((int(xs[j]) for j in range(k_end, len(xs)) if HAS_A[acts[j]] and not HAS_A[acts[j - 1]]), -1)}")
