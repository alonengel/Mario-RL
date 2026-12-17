import sys
from pathlib import Path
sys.path.insert(0, str(Path("work/scripts").resolve()))
import numpy as np
from common import load_trace, NAMES

t, res = load_trace(0)
ep, x, q = t["episode"], t["x_before"], t["q"]
qmax = q.max(1)
for r in res["episodes"]:
    e = r["episode"]
    rows = np.flatnonzero(ep == e)
    xe = x[rows]
    mx = r["max_x"]
    first = np.flatnonzero(xe >= mx - 10)
    f = first[0] if len(first) else -1
    low = qmax[rows] <= 5
    print(f"ep {e:2d} n {len(rows):4d} max_x {mx:4d} end {r['end']:10s} first>=max-10 at pos {f:4d}; "
          f"low rows {low.sum():4d}; low rows after first {low[f:].sum() if f>=0 else -1}; x==0 rows {(xe==0).sum()}")
# where is x == 0
z = np.flatnonzero(x == 0)
print("x==0 rows:", len(z), [(int(ep[i]), int(i - np.flatnonzero(ep == ep[i])[0])) for i in z[:20]])
for e in [3, 4, 15, 24, 28]:
    rows = np.flatnonzero(ep == e)
    xe = x[rows]
    print(e, "x every 50 pos:", xe[::50].tolist())
