"""goomba1: profile hidden units: where (x bins), in which vertical states, with what actions; W9 column.
python profile_unit.py U[,U...]"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
w = dict(np.load(ROOT / "base.npz"))
W9, b7 = w["9.weight"], w["7.bias"]
lab = np.load(OUT / "vlab.npy")
G = np.load(OUT / "groups.npz")
gap = G["gap"]
for u in [int(s) for s in sys.argv[1].split(",")]:
    h = H[:, u]
    on = h > 0
    print(f"===== unit {u}: b7 {b7[u]:+.3f}, active {on.mean():.3f} of all rows ({on.sum()}), mean when active {h[on].mean():.2f}, max {h.max():.2f}")
    print("  W9 column: " + " ".join(f"{NAMES[a]}:{W9[a, u]:+.3f}" for a in range(12)))
    bins = [0, 150, 200, 240, 260, 280, 300, 330, 430, 600, 700, 800, 1000, 4000]
    print("  by x bin: (n rows, frac active, mean act, frac active>=5)")
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (x >= b0) & (x < b1)
        if m.sum():
            print(f"    x {b0:4d}-{b1:4d}: n {m.sum():5d} frac {on[m].mean():.2f} mean {h[m].mean():6.2f} frac>=5 {(h[m] >= 5).mean():.2f}")
    print("  by vertical state (x 100-430):")
    for s in ["G", "LAND", "DESC", "RISE", "APEX"]:
        m = lab == s
        print(f"    {s:5s} n {m.sum():4d} frac {on[m].mean():.2f} mean {h[m].mean():6.2f} frac>=5 {(h[m] >= 5).mean():.2f}")
    m = (x >= 150) & (x <= 330)
    hi = m & (h >= 5)
    print(f"  x150-330 rows with act>=5: {hi.sum()}; by gap bins:")
    for g0, g1 in [(-50, 0), (0, 30), (30, 45), (45, 60), (60, 75), (75, 90), (90, 200)]:
        mm = m & (gap >= g0) & (gap < g1)
        if mm.sum():
            print(f"    gap {g0:4d}-{g1:4d}: n {mm.sum():3d} frac>=5 {(h[mm] >= 5).mean():.2f} mean {h[mm].mean():6.2f}  states {dict(zip(*np.unique(lab[mm & (h >= 5)], return_counts=True)))}")
