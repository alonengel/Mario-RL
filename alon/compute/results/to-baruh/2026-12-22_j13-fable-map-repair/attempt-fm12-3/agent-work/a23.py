"""Decompose the jump contrast  JC = mean Q(A-actions) - mean Q(non-A actions) = sum_u cj[u]*h[u] + bias  by hidden unit,
separately for falling / rising / ground states."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); rows, keepidx = z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
t, _ = load_trace(0); w = load_w(); d = describe_all(t)
H = t["hidden"][keepidx]; W8, b8 = w["8.weight"], w["8.bias"]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
cj = W8[J].mean(0) - W8[NJ].mean(0); bj = b8[J].mean() - b8[NJ].mean()
contrib = H * cj[None]
JC = contrib.sum(1) + bj
dk = {k: v[keepidx] for k, v in d.items()}
gr = dk["ground"]
need = sg & ((dk["e_dx"] <= 3) | (dk["wall_dx"] <= 1) | ((dk["pit_dx"] <= 1) & (dk["mr"] == 10)))
clear = sg & (dk["e_dx"] > 6) & (dk["wall_dx"] > 3) & (dk["pit_dx"] > 3)
classes = {"fall": fall, "rise": rise, "ground-need-jump": need, "ground-clear": clear, "still-air": sa}
print("bias term of jump contrast:", round(float(bj), 3))
for n, m in classes.items():
    print(f"{n:18s} n={m.sum():5d} mean JC {JC[m].mean():+.2f}  frac JC>0 {np.mean(JC[m] > 0):.2f}")
M = np.stack([contrib[m].mean(0) for m in classes.values()], 1)   # units x classes
order = np.argsort(-np.abs(M).max(1))[:45]
print("\nunit   cj   | mean contribution to JC in: " + "  ".join(classes))
for u in order:
    print(f"{u:4d} {cj[u]:+.2f} | " + "  ".join(f"{v:+7.2f}" for v in M[u]) + f" | mean act: " + "  ".join(f"{H[m, u].mean():6.2f}" for m in classes.values()))
print("\nsum over all units:", M.sum(0))
np.save("work/cj.npy", cj)
