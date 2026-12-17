"""R+A+B penalty carried by the stuck-mode units vs. the R+A+B deficit (Q[max]-Q[Rab])."""
import numpy as np

from common import load, SHORT

d = load()
ep, x, q, act, rnd, H, w, rmax = d["ep"], d["x"], d["q"], d["act"], d["rnd"], d["H"], d["w"], d["rmax"]
W9 = w["9.weight"]
mq = q.max(1)
U = [349, 367, 322, 432, 379]
others = [a for a in range(12) if a != 4]
pen = np.array([W9[others, h].mean() - W9[4, h] for h in U])
print("penalty per unit (mean_other - W9[Rab]):", dict(zip(U, pen.round(3))))
P = H[:, U] @ pen
S = H[:, [349, 322, 367, 379]].sum(1)
deficit = mq - q[:, 4]
for nm, m in (("S>=30", S >= 30), ("15<=S<30", (S >= 15) & (S < 30)), ("5<=S<15", (S >= 5) & (S < 15)),
              ("0<S<5", (S > 0) & (S < 5)), ("S==0", S == 0)):
    r = deficit[m] / np.maximum(P[m], 1e-6)
    print(f"{nm:9s} n={m.sum():5d}  P: med {np.median(P[m]):6.2f} p10 {np.percentile(P[m],10):6.2f} | deficit: med {np.median(deficit[m]):6.2f} "
          f"p90 {np.percentile(deficit[m],90):6.2f} max {deficit[m].max():6.2f} | deficit/P: p50 {np.percentile(r,50):6.3f} p90 {np.percentile(r,90):6.3f} "
          f"p99 {np.percentile(r,99):6.3f} max {r.max():8.3f} | Rab already max: {(deficit[m]==0).mean():.2f}")
# Same for R+A (action 2): penalty structure for R+A
pen2 = np.array([W9[[a for a in range(12) if a != 2], h].mean() - W9[2, h] for h in U])
print("R+A penalty per unit:", dict(zip(U, pen2.round(3))))
