"""Offline effect of 'rise units -> hold A' designs on recorded baseline states: P(greedy action has A) per state class."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); rows, keepidx = z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
t, _ = load_trace(0); w = load_w(); d = describe_all(t)
H = t["hidden"][keepidx]; Q = t["q"][keepidx]
dk = {k: v[keepidx] for k, v in d.items()}
d32 = rows[:, 3] - rows[:, 2]; d31 = rows[:, 3] - rows[:, 1]
J = [2, 4, 5, 7, 9]
need = sg & ((dk["e_dx"] <= 3) | (dk["wall_dx"] <= 1) | ((dk["pit_dx"] <= 1) & (dk["mr"] == 10)))
clear = sg & (dk["e_dx"] > 6) & (dk["wall_dx"] > 3) & (dk["pit_dx"] > 3)
classes = {"rise fast": ok & (d32 < 0), "rise slow": ok & (d32 == 0) & (d31 < 0), "apex(still-air)": sa, "fall fast": ok & (d32 > 0), "fall slow": ok & (d32 == 0) & (d31 > 0),
           "ground need-jump": need, "ground clear": clear, "ground other": sg & ~need & ~clear}

def pA(q):
    g = q.argmax(1)
    return np.isin(g, J)

def design(weights, delta=0.0):
    """weights: {unit: kappa}; delta: global penalty on A actions."""
    q = Q.copy()
    bonus = np.zeros(len(H), np.float32)
    for u, k in weights.items():
        bonus += k * H[:, u]
    q[:, J] += (bonus - delta)[:, None]
    return q

designs = {
 "baseline": ({}, 0),
 "A: S3 k=.5": ({503: .5, 113: .5, 277: .5}, 0),
 "B: S5 k=.5": ({503: .5, 113: .5, 277: .5, 254: .5, 289: .5}, 0),
 "C: S7 k=.5": ({503: .5, 113: .5, 277: .5, 254: .5, 289: .5, 402: .5, 318: .5}, 0),
 "D: S7 graded": ({503: .6, 113: .6, 277: .6, 254: .4, 289: .4, 402: .3, 318: .3}, 0),
 "E: S10 graded": ({503: .6, 113: .6, 277: .6, 254: .4, 289: .4, 402: .3, 318: .3, 469: .15, 95: .15, 158: .15}, 0),
 "F: S10 graded, delta 2": ({503: .6, 113: .6, 277: .6, 254: .4, 289: .4, 402: .3, 318: .3, 469: .15, 95: .15, 158: .15}, 2),
 "G: S10 k=.3, delta 2": ({u: .3 for u in [503, 113, 277, 254, 289, 402, 318, 469, 95, 158]}, 2),
 "H: delta 2 only": ({}, 2),
}
print(f"{'design':26s} " + " ".join(f"{c[:14]:>14s}" for c in classes))
print(f"{'n':26s} " + " ".join(f"{int(m.sum()):14d}" for m in classes.values()))
for name, (wts, delta) in designs.items():
    a = pA(design(wts, delta))
    print(f"{name:26s} " + " ".join(f"{a[m].mean():14.3f}" for m in classes.values()))
