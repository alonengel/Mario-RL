"""Structure of W8: which hidden units drive jump-vs-no-jump, right-vs-left, B-vs-no-B."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t, r = load_trace(0)
w = load_w()
d = describe_all(t)
H = t["hidden"]; W8 = w["8.weight"]
keep = (d["mr"] >= 0) & (t["step"] < 400)
Hk = H[keep]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
RT = [1, 2, 3, 4]; LF = [6, 7, 8, 9]
cj = W8[J].mean(0) - W8[NJ].mean(0)
crl = W8[RT].mean(0) - W8[LF].mean(0)
cb = W8[[3, 4, 8, 9]].mean(0) - W8[[1, 2, 6, 7]].mean(0)
mean_act = Hk.mean(0); std_act = Hk.std(0)
print("Contribution std to jump contrast (cj*std_act), top 25 units:")
gr = d["ground"][keep]; fall = (d["dr"] > 0)[keep]; rise = (d["dr"] < 0)[keep]
e3 = (d["e_dx"] <= 3)[keep]; w2 = (d["wall_dx"] <= 2)[keep]; p2 = ((d["pit_dx"] <= 2) & (d["mr"] == 10))[keep]
def line(u):
    a = Hk[:, u]
    def m(mask):
        return a[mask].mean() if mask.any() else float("nan")
    return (f"unit {u:3d} cj {cj[u]:+.2f} crl {crl[u]:+.2f} cb {cb[u]:+.2f} | mean {mean_act[u]:5.2f} std {std_act[u]:5.2f} | ground {m(gr):5.2f} air {m(~gr):5.2f} "
            f"fall {m(fall):5.2f} rise {m(rise):5.2f} | g&enemy<=3 {m(gr & e3):5.2f} g&wall<=2 {m(gr & w2):5.2f} g&pit<=2 {m(gr & p2):5.2f} g&clear {m(gr & ~e3 & ~w2 & ~p2):5.2f}")
for u in np.argsort(-np.abs(cj) * std_act)[:30]:
    print(line(u))
print("\nRight-vs-left contrast, top 15:")
for u in np.argsort(-np.abs(crl) * std_act)[:15]:
    print(line(u))
print("\nB contrast, top 10:")
for u in np.argsort(-np.abs(cb) * std_act)[:10]:
    print(line(u))
# decomposition of the Q differences actually used
q = t["q"][keep]
jq = q[:, J].max(1) - q[:, NJ].max(1)
print("\nbest-jump minus best-nonjump: pct", np.percentile(jq, [5, 25, 50, 75, 95]))
for name, m in [("ground", gr), ("air", ~gr), ("fall", fall), ("rise", rise), ("g&enemy<=3", gr & e3), ("g&wall<=2", gr & w2), ("g&pit<=2", gr & p2), ("g&clear", gr & ~e3 & ~w2 & ~p2)]:
    print(f"  {name:12s} n={m.sum():5d} jump-nonjump margin pct(10,25,50,75,90): {np.percentile(jq[m], [10, 25, 50, 75, 90])}")
