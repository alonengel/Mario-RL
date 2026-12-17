"""Analyse the enemy-erasing ablation: effect of the enemy on Q (centred), the A preference and on hidden units.
Usage: python work/analysis/enemies/ablate_stats.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
a = dict(np.load(HERE / "ablate_000.npz"))
w = base()
W9 = w["9.weight"].astype(np.float64)
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
rows, rel, q0, q1, h0, h1 = a["rows"], a["rel"], a["q0"], a["q1"], a["h0"], a["h1"]
ok = a["nchg"] > 20
print("rows", len(rows), "with >20 px erased", ok.sum())


def apref(q):
    return q[:, HA].max(1) - q[:, ~HA].max(1)


dq = (q0 - q0.mean(1, keepdims=True)) - (q1 - q1.mean(1, keepdims=True))
dap = apref(q0) - apref(q1)
qm = q0.max(1)
og = z["on_ground"][rows]
canj = z["can_jump"][rows]
for lo, hi in ((-30, 0), (0, 20), (20, 40), (40, 60), (60, 90), (90, 140)):
    m = ok & (rel >= lo) & (rel < hi) & (qm > 20)
    if m.sum() == 0:
        continue
    flip = (q0[m].argmax(1) != q1[m].argmax(1)).mean()
    print(f"rel [{lo:4d},{hi:4d}) n {m.sum():4d} | mean dQcentred:", dq[m].mean(0), f"| dAPref mean {dap[m].mean():+.2f} median {np.median(dap[m]):+.2f}"
          f" | qmax orig {q0[m].max(1).mean():6.1f} abl {q1[m].max(1).mean():6.1f} | argmax changes {flip:.2f}")
print("--- on the ground only (qmax>20)")
for lo, hi in ((-30, 0), (0, 20), (20, 40), (40, 60), (60, 90), (90, 140)):
    m = ok & (rel >= lo) & (rel < hi) & (qm > 20) & og
    if m.sum() == 0:
        continue
    print(f"rel [{lo:4d},{hi:4d}) n {m.sum():4d} | dAPref mean {dap[m].mean():+.2f} | dQmax {(q0[m].max(1)-q1[m].max(1)).mean():+.2f}"
          f" | greedy A orig {HA[q0[m].argmax(1)].mean():.2f} abl {HA[q1[m].argmax(1)].mean():.2f}")
# hidden units that respond to the enemy: mean |dh| and mean dh, near (rel 0..90, qmax>20)
m = ok & (rel >= 0) & (rel < 90) & (qm > 20)
dh = (h0 - h1)[m]
mean_dh = dh.mean(0)
mabs = np.abs(dh).mean(0)
Wc = W9 - W9.mean(0, keepdims=True)
order = np.argsort(-mabs)[:20]
print("\nunits with the largest mean |dh| (enemy present minus erased), rel 0..90, qmax>20, n", m.sum())
for u in order:
    contrib = mean_dh[u] * Wc[:, u]
    print(f" unit {u:3d} mean dh {mean_dh[u]:+.3f} mean|dh| {mabs[u]:.3f} act(orig) {h0[m][:, u].mean():.3f} | W9c[R+A+B]-W9c[R+B] {Wc[4,u]-Wc[3,u]:+.3f}"
          f" W9c[R+A]-W9c[R] {Wc[2,u]-Wc[1,u]:+.3f} | contrib to dQc (R,R+A,R+B,R+A+B,A,L+A):",
          np.array([contrib[1], contrib[2], contrib[3], contrib[4], contrib[5], contrib[7]]))
# how much of dAPref is explained by the top units
tot = dh @ Wc.T
print("\nmean dQc from all units:", tot.mean(0))
# contributions to the (R+A+B - R+B) difference by unit
d43 = dh * (Wc[4] - Wc[3])[None, :]
o2 = np.argsort(-np.abs(d43.mean(0)))[:12]
print("units contributing most to d(Q[R+A+B]-Q[R+B]) (mean):", [(int(u), round(float(d43.mean(0)[u]), 3)) for u in o2],
      " total", round(float(d43.sum(1).mean()), 3))
