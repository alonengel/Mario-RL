"""Print Mario's height trajectory for each episode in an x window. usage: approach.py CALL X0 X1"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
call, x0, x1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
res = json.loads((ROOT / "log" / "calls" / f"{call:03d}" / "result.json").read_text())
q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
for r in res["episodes"]:
    e = r["episode"]
    idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= x0) & (t["x_before"] <= x1))
    if idx.size == 0:
        continue
    s = []
    for i in idx:
        h = 72 - p["bottom"][i] if p["bottom"][i] >= 0 else -9  # rows above ground (approx), -9 = not found
        s.append(f"{t['x_before'][i]}:{'J' if t['action'][i] else '_'}{'*' if t['random'][i] else ''}h{h}({dq[i]:+.1f})")
    print(f"ep{e:2d} max{r['max_x']:5d} {r['end'][:4]} | " + " ".join(s))
