"""Check Mario's screen x (x_before - cumulative scroll) during steady scrolling, per episode (assuming S0 = 0)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
t, res = load_trace(0)
z = np.load(OUT / "scroll.npz")
inc = z["inc"].copy()
ep = t["episode"]
x = t["x_before"].astype(int)
first = inc < 0
inc[first] = 0
for e in range(30):
    rr = np.flatnonzero(ep == e)
    C = np.cumsum(inc[rr])
    m = x[rr] - C  # screen x if S0 = 0
    # steady scrolling: this and previous two increments >= 8
    ii = inc[rr]
    steady = np.zeros(len(rr), bool)
    steady[2:] = (ii[2:] >= 8) & (ii[1:-1] >= 8) & (ii[:-2] >= 8)
    vals = m[steady]
    if len(vals):
        u, c = np.unique(vals, return_counts=True)
        top = sorted(zip(c.tolist(), u.tolist()), reverse=True)[:5]
    else:
        top = []
    print(f"ep {e:2d} first x {x[rr[0]]:4d}  steady n={steady.sum():3d}  m(S0=0) steady values (count,value): {top}"
          f"   min m {m.min()}")
