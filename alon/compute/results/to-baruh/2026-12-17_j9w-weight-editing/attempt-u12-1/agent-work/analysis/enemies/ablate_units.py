"""Enemy-selective hidden units from the ablation: units whose activation mostly disappears when the enemy is erased.
Usage: python work/analysis/enemies/ablate_units.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
res, tr = load_call(0)
a = dict(np.load(HERE / "ablate_000.npz"))
w = base()
W9 = w["9.weight"].astype(np.float64)
Wc = W9 - W9.mean(0, keepdims=True)
W7 = w["7.weight"]
rown = np.linalg.norm(W7, axis=1)
rows, rel, h0, h1, q0, q1 = a["rows"], a["rel"], a["h0"], a["h1"], a["q0"], a["q1"]
ok = (a["nchg"] > 20)
H = tr["hidden"].astype(np.float32)
for lo, hi, name in ((0, 60, "near (0..60 px ahead)"), (60, 140, "far (60..140 px ahead)"), (-30, 0, "behind/overlap (-30..0)")):
    m = ok & (rel >= lo) & (rel < hi)
    d = (h0 - h1)[m]
    mean0, mean1 = h0[m].mean(0), h1[m].mean(0)
    # selectivity: mean increase relative to the unit's overall std over all recorded rows
    sd = H.std(0) + 1e-3
    sel = d.mean(0) / sd
    print(f"\n== {name}: n {m.sum()}")
    for u in np.argsort(-sel)[:8]:
        print(f" +unit {u:3d} dh {d.mean(0)[u]:+.3f} (with {mean0[u]:.3f} / erased {mean1[u]:.3f}) sel {sel[u]:+.2f} rowL2 {rown[u]:.2f}"
              f" W9c: R+A+B {Wc[4,u]:+.3f} R+B {Wc[3,u]:+.3f} R+A {Wc[2,u]:+.3f} R {Wc[1,u]:+.3f} A {Wc[5,u]:+.3f} L {Wc[6,u]:+.3f} L+A {Wc[7,u]:+.3f} noop {Wc[0,u]:+.3f}")
    for u in np.argsort(sel)[:5]:
        print(f" -unit {u:3d} dh {d.mean(0)[u]:+.3f} (with {mean0[u]:.3f} / erased {mean1[u]:.3f}) sel {sel[u]:+.2f} rowL2 {rown[u]:.2f}"
              f" W9c: R+A+B {Wc[4,u]:+.3f} R+B {Wc[3,u]:+.3f} R+A {Wc[2,u]:+.3f} R {Wc[1,u]:+.3f} A {Wc[5,u]:+.3f} L {Wc[6,u]:+.3f} L+A {Wc[7,u]:+.3f} noop {Wc[0,u]:+.3f}")
    print(" total |dQ centred| mean per action:", np.abs((q0 - q0.mean(1, keepdims=True)) - (q1 - q1.mean(1, keepdims=True)))[m].mean(0))
