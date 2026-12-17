"""Pre-activation statistics of ALL 512 units (incl. dead ones) for takeoff (sg 1..2 rising) vs late descent vs ground,
in the gap and globally. A unit whose pre-activation is higher for takeoff than for every descent/ground state could be
turned into a takeoff detector by raising its bias. Prints the best candidates by the gap between TO's 20th percentile
and the descent/ground 95th percentiles."""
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
x = t["x_before"]
H = t["hidden"].astype(np.float32)
h, hprev, sg = ph["h"], ph["hprev"], ph["since_ground"]
dh = h - hprev
Z = F @ W7.T + b7
dead = ~(H > 0).any(0)
for lo, hi in ((640, 721), (0, 3200)):
    reg = exact & (x >= lo) & (x <= hi) & np.isfinite(h) & np.isfinite(dh)
    TO = reg & (sg >= 1) & (sg <= 2) & (dh > 3) & (h <= 40)
    LD = reg & (dh < -3) & (h <= 35)
    GR = reg & (h < 4)
    t20 = np.percentile(Z[TO], 20, axis=0)
    l95 = np.percentile(Z[LD], 95, axis=0)
    g95 = np.percentile(Z[GR], 95, axis=0)
    sep = t20 - np.maximum(l95, g95)
    sd = Z[reg].std(0) + 1e-3
    score = sep / sd
    print(f"=== x {lo}-{hi}: TO {TO.sum()} LD {LD.sum()} GR {GR.sum()}")
    for u in np.argsort(-score)[:12]:
        print(f"  unit {u:3d} {'dead' if dead[u] else 'live'}  TO p20 {t20[u]:7.2f} med {np.median(Z[TO, u]):7.2f} | LD p95 {l95[u]:7.2f} med {np.median(Z[LD, u]):7.2f} | GR p95 {g95[u]:7.2f} | sd {sd[u]:6.2f} score {score[u]:5.2f}")
