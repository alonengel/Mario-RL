"""Offline effect of rise-unit bonus designs (bonus on R+A and R+A+B only) on the recorded baseline states."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=3, suppress=True)
z = np.load("work/c3_base.npz"); rows, keepidx = z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
t, _ = load_trace(0); d = describe_all(t)
H = t["hidden"][keepidx]; Q = t["q"][keepidx]
dk = {k: v[keepidx] for k, v in d.items()}
mr = rows[:, 3]; d32 = rows[:, 3] - rows[:, 2]; d31 = rows[:, 3] - rows[:, 1]
J = [2, 4, 5, 7, 9]
need = sg & ((dk["e_dx"] <= 3) | (dk["wall_dx"] <= 1) | ((dk["pit_dx"] <= 1) & (dk["mr"] == 10)))
clear = sg & (dk["e_dx"] > 6) & (dk["wall_dx"] > 3) & (dk["pit_dx"] > 3)
classes = {"rise r7-9": ok & (d32 < 0) & (mr >= 7), "rise r<=6": ok & (d32 < 0) & (mr <= 6), "rise slow": ok & (d32 == 0) & (d31 < 0), "apex": sa, "fall fast": ok & (d32 > 0), "fall slow": ok & (d32 == 0) & (d31 > 0),
           "gnd need": need, "gnd clear": clear, "gnd other": sg & ~need & ~clear}
G = {503: .6, 113: .6, 277: .6, 254: .4, 289: .4, 402: .3, 318: .3, 469: .15, 95: .15, 158: .15}
def bonus_of(wts):
    b = np.zeros(len(H), np.float32)
    for u, k in wts.items():
        b += k * H[:, u]
    return b
designs = {
 "baseline": {},
 "G x1": G, "G x1.5": {u: 1.5 * k for u, k in G.items()}, "G x2": {u: 2 * k for u, k in G.items()},
 "pure7 x2 (no 469,95,158)": {u: 2 * k for u, k in G.items() if u not in (469, 95, 158)},
 "flat .5 on 10": {u: .5 for u in G}, "flat 1 on 10": {u: 1. for u in G},
}
print(f"{'P(greedy has A)':26s} " + " ".join(f"{c:>10s}" for c in classes))
for name, wts in designs.items():
    q = Q.copy(); b = bonus_of(wts)
    q[:, [2, 4]] += b[:, None]
    g = q.argmax(1)
    print(f"{name:26s} " + " ".join(f"{np.isin(g[m], J).mean():10.3f}" for m in classes.values()))
print(f"\n{'P(greedy moves right)':26s} " + " ".join(f"{c:>10s}" for c in classes))
for name, wts in designs.items():
    q = Q.copy(); b = bonus_of(wts)
    q[:, [2, 4]] += b[:, None]
    g = q.argmax(1)
    print(f"{name:26s} " + " ".join(f"{np.isin(g[m], [1, 2, 3, 4]).mean():10.3f}" for m in classes.values()))
