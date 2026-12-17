"""Mid/high-regime rows where an edit changes the A state relative to the base argmax (A held before):
where are they (x, distance to pipe block point) and what is the base Qmax trend (rising = jump in progress)?"""
import numpy as np

from lr_common import HAS_A, HERE, NAMES, basic

d = basic()
g = np.load(HERE / "geometry.npz")
z = np.load(HERE / "edit_rows.npz")
rows, a0, reg = z["rows"], z["a0"], z["reg"]
x, ep, pos, prev = d["x"][rows], d["ep"][rows], d["pos"][rows], d["prev_act"][rows]
qmax = d["qmax"][rows]
dpipe = g["dpipe"][rows]
prevA = (prev >= 0) & HAS_A[np.maximum(prev, 0)]
# next-row Qmax (same episode) to see whether the value is climbing (typical of a jump that is clearing an obstacle)
nxt = np.r_[rows[1:], rows[-1]]
same = np.r_[ep[1:] == ep[:-1], False]
qnext = np.where(same, d["qmax"][nxt], np.nan)
for k in ("E1a", "E1b", "E1c"):
    a1 = np.load(HERE / f"edit_{k}_argmax.npy")
    for r in ("mid", "high"):
        cut = (a1 != a0) & (reg == r) & prevA & HAS_A[a0] & ~HAS_A[a1]
        press = (a1 != a0) & (reg == r) & ~prevA & ~HAS_A[a0] & HAS_A[a1]
        for name, m in (("releases held A", cut), ("presses fresh A", press)):
            if m.sum() == 0:
                continue
            nearblk = np.sum(m & (np.abs(dpipe) <= 3))
            climbing = np.sum(m & (qnext > qmax + 5))
            xs = x[m]
            print(f"{k} {r:4s} {name}: n={m.sum():3d}; at a pipe block point (|dpipe|<=3): {nearblk}; Qmax climbs >5 next row: {climbing}; "
                  f"x ranges: <440:{np.sum(xs < 440)} 440-600:{np.sum((xs >= 440) & (xs < 600))} 600-700:{np.sum((xs >= 600) & (xs < 700))} "
                  f"700-900:{np.sum((xs >= 700) & (xs < 900))} >=900:{np.sum(xs >= 900)}")
            if k == "E1b" and r == "mid" and name == "releases held A":
                ii = np.flatnonzero(m & (np.abs(dpipe) <= 3))
                print("    at block points: " + " ".join(f"{ep[i]}:{pos[i]}:{x[i]}:{NAMES[a0[i]]}>{NAMES[a1[i]]}:Q{qmax[i]:.0f}->{qnext[i]:.0f}" for i in ii))
