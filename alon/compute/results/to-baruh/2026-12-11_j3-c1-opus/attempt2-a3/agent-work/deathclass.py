"""Classify enemy deaths (not pits) by Mario's state in the last decisions before death."""
import json
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
pits = [(1100, 1145), (1370, 1430), (2440, 2490)]
from collections import Counter
cnt = Counter(); details = []
for call in (0, 1, 2, 3):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    res = json.loads((ROOT / "log" / "calls" / f"{call:03d}" / "result.json").read_text())
    q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]; h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
    for r in res["episodes"]:
        if r["end"] != "died" or any(a <= r["max_x"] <= b for a, b in pits): continue
        idx = np.flatnonzero(t["episode"] == r["episode"])[-4:]
        a = t["action"][idx]; hh = h[idx]; d = dq[idx]
        last_air = [(0 if v == 99 else v) > 3 for v in hh]
        # A held at the end: was the last press continuous since being on the ground?
        if not any(last_air[-3:]):
            if a[-1] == 1 and a[-2] == 1: k = "ground, A held (J J), wants jump" if d[-1] > 0 else "ground, A held"
            elif a[-1] == 0 and d[-1] <= 0: k = "ground, no jump wanted (dq<=0)"
            else: k = "ground, other"
        else:
            k = "in air shortly before death (landing/hop)"
        cnt[k] += 1
        details.append((call, r["episode"], r["max_x"], k, " ".join(f"{'J' if a[i] else '_'}h{hh[i]}({d[i]:+.1f})" for i in range(len(idx)))))
for k, v in cnt.most_common(): print(f"{v:3d}  {k}")
print()
for c, e, mx, k, s in details[-30:]:
    print(f"call{c} ep{e:2d} x{mx:5d} [{k}] {s}")
