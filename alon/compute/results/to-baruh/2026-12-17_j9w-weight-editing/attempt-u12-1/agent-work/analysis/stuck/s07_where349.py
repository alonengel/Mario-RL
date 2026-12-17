"""Where are the stuck units active outside stuck states? (call 0)
Usage: python work/analysis/stuck/s07_where349.py [UNIT]
Prints, for rows with qmax >= 5, the activation of UNIT by x region and qmax band, and lists episodes/steps with high activation."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

u = int(sys.argv[1]) if len(sys.argv) > 1 else 349
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
H = tr["hidden"].astype(np.float32)
q = tr["q"].astype(np.float64)
qmax = q.max(1)
xb, ep, st = tr["x_before"], tr["episode"], tr["step"]
h = H[:, u]
edges = [0, 300, 330, 440, 480, 560, 590, 600, 640, 700, 719, 724, 760, 800, 880, 900, 1000, 4000]
print(f"unit {u}: by x region: n, frac(h>3) for q<5 | 5<=q<20 | 20<=q<50 | q>=50 ; mean h")
for a, b in zip(edges[:-1], edges[1:]):
    m = (xb >= a) & (xb < b)
    parts = []
    for lo, hi in [(-1e9, 5), (5, 20), (20, 50), (50, 1e9)]:
        mm = m & (qmax >= lo) & (qmax < hi)
        parts.append(f"{mm.sum():5d} {np.mean(h[mm] > 3) if mm.sum() else 0:4.2f} {h[mm].mean() if mm.sum() else 0:5.1f}")
    print(f"  x {a:4d}-{b:4d}: " + " | ".join(parts))
# qmax vs h correlation
print("corr(h, qmax) all rows:", np.corrcoef(h, qmax)[0, 1].round(3))
# for rows q>=20 with h>3: list
mm = np.flatnonzero((qmax >= 20) & (h > 3))
print(f"rows with qmax>=20 and h>3: {len(mm)}; by episode:", np.bincount(ep[mm], minlength=30).tolist())
SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
for i in mm[:80]:
    print(f"   ep {ep[i]:2d} step {st[i]:4d} x {xb[i]:4d} feet {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:5.1f} g{int(z['on_ground'][i])} "
          f"qmax {qmax[i]:6.2f} h {h[i]:5.1f} act {SHORT[tr['action'][i]]} greedy {SHORT[q[i].argmax()]} gap {np.sort(q[i])[-1]-np.sort(q[i])[-2]:.2f}")
