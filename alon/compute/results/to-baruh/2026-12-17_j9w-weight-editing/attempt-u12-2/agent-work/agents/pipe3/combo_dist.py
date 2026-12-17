"""Distribution of a combined pre-activation z = sum_k z_unit_k (units given) over regions, to choose a threshold.
python combo_dist.py U1[,U2..]"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
F = fz["feat"].astype(np.float32)
exact = fz["exact"]
w = dict(np.load(ROOT / "base.npz"))
W7, b7 = w["7.weight"], w["7.bias"]
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
x, ep, q = t["x_before"], t["episode"], t["q"]
h = ph["h"]
units = [int(u) for u in sys.argv[1].split(",")]
z = F @ W7[units].sum(0) + b7[units].sum()
N = len(x)
premax = np.zeros(N, bool)
for e in range(30):
    m = np.flatnonzero(ep == e)
    mx = res["episodes"][e]["max_x"]
    k = m[np.argmax(x[m] >= mx - 2)]
    premax[m[m < k]] = True
regions = {
    "BASE3 x717-723 h<4": (x >= 717) & (x <= 723) & (h < 4),
    "TOP2 x609-614": (x >= 609) & (x <= 614),
    "BASE2 x590-595": (x >= 590) & (x <= 595),
    "pipe2 walk-back 483-589 maxQ<20": (x >= 483) & (x < 590) & (q.max(1) < 20),
    "stuck 3-4 x800-899 maxQ<10": (x >= 800) & (x <= 899) & (q.max(1) < 10),
    "normal maxQ>40": q.max(1) > 40,
    "pre-max all": premax,
    "pre-max & maxQ>20": premax & (q.max(1) > 20),
}
print("combined units", units)
for name, m in regions.items():
    mm = m & exact
    v = z[mm]
    print(f"  {name:34s} n={mm.sum():5d}  min {v.min():7.2f} p5 {np.percentile(v, 5):7.2f} p50 {np.percentile(v, 50):7.2f} p95 {np.percentile(v, 95):7.2f} max {v.max():7.2f}")
