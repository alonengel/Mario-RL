"""Goomba position when Mario first reaches x >= X: python goomba1.py CALLDIR X"""
import json
import sys

import numpy as np

sys.path.insert(0, "work/scripts")
from track import blobs, sprite_like  # noqa: E402

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d, X = sys.argv[1], int(sys.argv[2])
t = np.load(f"{d}/trace.npz")
res = json.load(open(f"{d}/result.json"))
for r in res["episodes"]:
    e = r["episode"]
    rows = np.flatnonzero(t["episode"] == e)
    k = np.flatnonzero(t["x_before"][rows] >= X)
    if not len(k):
        continue
    i = rows[k[0]]
    bs = [b for b in blobs(t["picture"][i]) if sprite_like(b) and b[1] >= 66]
    seq = " ".join(f"{t['x_before'][j]}{S[t['action'][j]]}" for j in rows[k[0]:k[0] + 6])
    print(f"ep {e:2d} max {r['max_x']:5d} {'DIED<330' if r['max_x'] < 330 else '        '} step {t['step'][i]:3d} x {t['x_before'][i]} "
          f"ground blobs (r0,r1,c0,c1): {[b[:4] for b in bs]}  next: {seq}")
