"""Which hidden units already encode simple facts (falling, rising, ground, enemy near, wall, pit)?"""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t, r = load_trace(0)
w = load_w()
d = describe_all(t)
H = t["hidden"]
act = np.flatnonzero((H > 0).mean(0) > 0.005)
print("units active in >0.5% of states:", len(act))

W8 = w["8.weight"]
def report(name, m, base, k=8):
    pos, neg = H[m & base][:, act], H[~m & base][:, act]
    # fraction-active difference and d'
    fp, fn = (pos > 0).mean(0), (neg > 0).mean(0)
    dp = (pos.mean(0) - neg.mean(0)) / (np.sqrt(0.5 * (pos.var(0) + neg.var(0))) + 1e-6)
    o = np.argsort(-np.abs(dp))[:k]
    print(f"\n== {name}: pos {len(pos)} neg {len(neg)}")
    for i in o:
        u = act[i]
        col = W8[:, u]
        print(f"  unit {u:3d} d' {dp[i]:+.2f} active pos {fp[i]:.2f} neg {fn[i]:.2f} mean pos {pos[:, i].mean():6.2f} neg {neg[:, i].mean():6.2f} | W8 col - mean: {col - col.mean()}")

valid = d["mr"] >= 0
keep = valid & (t["step"] < 400)
report("falling (dr>0) among all", d["dr"] > 0, keep)
report("rising (dr<0) among all", d["dr"] < 0, keep)
report("on ground", d["ground"], keep)
report("enemy dx<=3 (on ground states)", d["e_dx"] <= 3, keep & d["ground"])
report("wall dx<=2 (on ground states)", d["wall_dx"] <= 2, keep & d["ground"])
report("pit dx<=2 (ground, row 10)", d["pit_dx"] <= 2, keep & d["ground"] & (d["mr"] == 10))
