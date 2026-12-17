"""Inspect scroll-increment estimates that disagree with Mario's x movement."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace, stack_index  # noqa: E402

OUT = Path(__file__).resolve().parent
t, res = load_trace(0)
z = np.load(OUT / "scroll.npz")
inc, cost, dx = z["inc"], z["cost"], z["dx"]
ep = t["episode"]
x = t["x_before"].astype(int)
_, _, pos = stack_index(t)
first = inc < 0
# first x per episode
for r in res["episodes"]:
    e = r["episode"]
    rr = np.flatnonzero(ep == e)
    print(f"ep {e:2d} start_steps {r['start_steps']:2d} first x {x[rr[0]]:4d} nrows {len(rr)}  "
          f"total scroll {inc[rr[1:]].sum():5d}  x range {x[rr].min()}..{x[rr].max()}")
bad = np.flatnonzero((~first) & (inc > np.maximum(dx, 0)))
print("\ninc > max(dx,0):", len(bad))
srt = np.sort(cost, axis=1)
for i in bad[:60]:
    print(f"ep {ep[i]:2d} pos {pos[i]:4d} x {x[i - 1]}->{x[i]} dx {dx[i]:3d} inc {inc[i]:2d} cost[best] {cost[i, inc[i]]:.2f} "
          f"cost[dx] {cost[i, max(0, min(15, dx[i]))]:.2f} 2nd-best gap {srt[i, 1] - srt[i, 0]:.2f}")
