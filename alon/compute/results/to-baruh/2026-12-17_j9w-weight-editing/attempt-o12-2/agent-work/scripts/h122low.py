"""Lowest flip-c decisions in surviving first-goomba episodes, with context. python h122low.py CALLDIR[,CALLDIR]"""
import json
import sys

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
out = []
for d in sys.argv[1].split(","):
    t = np.load(f"{d}/trace.npz")
    res = json.load(open(f"{d}/result.json"))
    mx = {r["episode"]: r["max_x"] for r in res["episodes"]}
    h = t["hidden"][:, 122].astype(np.float32)
    for i in np.flatnonzero((h > 2) & HAS_A[t["action"]] & ~t["random"]):
        x = t["x_before"][i]
        if 230 <= x <= 330 and mx[t["episode"][i]] >= 340:
            c = (t["q"][i, t["action"][i]] - t["q"][i, 3]) / h[i]
            out.append((c, d[-3:], t["episode"][i], i, t))
out.sort(key=lambda r: r[0])
for c, call, e, i, t in out[:5]:
    prev = " ".join(f"{t['x_before'][j]}{S[t['action'][j]]}" for j in range(i - 3, i + 3) if t["episode"][j] == e)
    print(f"c={c:.3f} call {call} ep {e} x {t['x_before'][i]} act {S[t['action'][i]]} h122 {t['hidden'][i, 122]:.1f}  context: {prev}")
