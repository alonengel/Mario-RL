"""Greedy action vs posture in stuck situations (call 0).
Usage: python work/analysis/stuck/s06_posture.py
For each situation (pipe-2 top region, x-812 edge, pipe-3 base, pipe-4 base, gap 1-2), groups rows by posture:
 stand (on_ground & |dy|<=1), rise (airborne & dy<=-1), apex (airborne & dy==0), fall (airborne & dy>=1), land (landing)
and prints greedy action counts, mean a_pref (best A-action Q minus best non-A Q), and the per-episode split."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
q = tr["q"].astype(np.float64)
qmax = q.max(1)
xb, ep = tr["x_before"], tr["episode"]
feet, dy = z["mario_row_bottom"], z["dy"]
og, air, land = z["on_ground"].astype(bool), z["airborne"].astype(bool), z["landing"].astype(bool)
g = q.argmax(1)
post = np.full(len(xb), "other", dtype=object)
post[og & (np.abs(np.nan_to_num(dy, nan=0)) <= 1)] = "stand"
post[air & (dy <= -1)] = "rise"
post[air & (dy == 0)] = "apex"
post[air & (dy >= 1)] = "fall"
post[land] = "land"
sits = {
    "P2TOP region x609-640 q<5": (xb >= 609) & (xb <= 640) & (qmax < 5),
    "EDGE812 x809-830 q<5": (xb >= 809) & (xb <= 830) & (qmax < 5),
    "P3BASE x715-723 q<5": (xb >= 715) & (xb <= 723) & (qmax < 5),
    "GAP23 x641-714 q<5": (xb >= 641) & (xb <= 714) & (qmax < 5),
    "P4 x860-899 q<5": (xb >= 860) & (xb <= 899) & (qmax < 5),
    "GAP12 x483-595 q<8": (xb >= 483) & (xb <= 595) & (qmax < 8),
}
for name, m in sits.items():
    print(f"=== {name}: n {m.sum()}  episodes {np.unique(ep[m]).tolist()}")
    for p in ["stand", "rise", "apex", "fall", "land", "other"]:
        mm = m & (post == p)
        if mm.sum() == 0:
            continue
        c = np.bincount(g[mm], minlength=12)
        ap = z["a_pref"][mm]
        print(f"   {p:5s} n {mm.sum():5d} greedy " + " ".join(f"{SHORT[a]}:{c[a]}" for a in range(12) if c[a]) +
              f" | a_pref mean {ap.mean():.3f} frac<0 {np.mean(ap < 0):.2f} | Q[RAB]-qmax mean {np.mean(q[mm, 4] - qmax[mm]):.2f}"
              f" Q[RB]-qmax {np.mean(q[mm, 3] - qmax[mm]):.2f} Q[RA]-qmax {np.mean(q[mm, 2] - qmax[mm]):.2f}")
