"""List takeoff decisions (on ground, previous action 0, this action J by the network) and their dq, by x-region."""
import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
x, a, r, ep = t["x_before"], t["action"], t["random"], t["episode"]
q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
N = len(x)
tk = [i for i in range(1, N) if ep[i] == ep[i - 1] and a[i] == 1 and a[i - 1] == 0 and h[i] <= 3 and not r[i]
      and i + 1 < N and ep[i + 1] == ep[i] and 3 < h[i + 1] < 99]
tk = np.array(tk)
print("takeoffs:", len(tk))
regions = [(0, 300), (300, 450), (450, 610), (610, 740), (740, 915), (915, 1000), (1000, 1110), (1110, 1300), (1300, 1380), (1380, 1600), (1600, 2100)]
for r0, r1 in regions:
    s = tk[(x[tk] >= r0) & (x[tk] < r1)]
    if len(s) == 0:
        continue
    v = np.sort(dq[s])
    print(f"{r0:4d}-{r1:4d} n={len(s):3d} dq<0.5: {np.mean(v < 0.5):.2f}  dq<1: {np.mean(v < 1):.2f} | " + " ".join(f"{z:+.1f}" for z in v))
