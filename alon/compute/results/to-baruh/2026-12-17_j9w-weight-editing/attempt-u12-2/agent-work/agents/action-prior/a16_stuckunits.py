"""Stuck-selective units: activation distributions and their contribution to the non-right margin."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
feat, exact, idx = load_feat()
w = load_w()
Q, H = q_from_feat(feat, w)
W9, b9 = w["9.weight"], w["9.bias"]
cat = category(q.max(1))
g = ~rnd
M = margin(q)
st_m, no_m, in_m = cat == 0, cat == 2, cat == 1
active = np.flatnonzero((H > 0).any(0))
# selectivity: mean stuck activation vs 95th percentile of normal activation
rows = []
for h in active:
    s = H[st_m, h]
    n = H[no_m, h]
    i_ = H[in_m, h]
    rows.append((np.percentile(s, 10) - np.percentile(n, 95), h))
rows.sort(reverse=True)
print("unit | stuck: frac>0 p10 p50 p90 | normal: frac>0 p50 p90 p95 p99 max | interm: frac>0 p50 p90 | W9 R-mean minus NR-mean")
for sc, h in rows[:14]:
    s, n, i_ = H[st_m, h], H[no_m, h], H[in_m, h]
    dRN = W9[RIGHT, h].mean() - W9[NONRIGHT, h].mean()
    print(f"{h:4d} | {np.mean(s>0):.2f} {np.percentile(s,10):5.1f} {np.median(s):5.1f} {np.percentile(s,90):5.1f} | "
          f"{np.mean(n>0):.2f} {np.median(n):5.1f} {np.percentile(n,90):5.1f} {np.percentile(n,95):5.1f} {np.percentile(n,99):5.1f} {n.max():5.1f} | "
          f"{np.mean(i_>0):.2f} {np.median(i_):5.1f} {np.percentile(i_,90):5.1f} | {dRN: .4f}")
# contribution of each unit to M-like quantity: (max NR) - (max R) is nonlinear; use mean NR minus mean R direction
d = W9[NONRIGHT].mean(0) - W9[RIGHT].mean(0)
print("\nmean over stuck states of hidden contribution to (meanQ_NR - meanQ_R):", float((H[st_m] @ d).mean()),
      " bias part:", float(b9[NONRIGHT].mean() - b9[RIGHT].mean()))
contrib = (H[st_m] * d).mean(0)
o = np.argsort(-contrib)
print("top units pushing toward non-right in stuck states (unit, mean contribution):", [(int(h), round(float(contrib[h]), 3)) for h in o[:10]])
contribN = (H[no_m] * d).mean(0)
print("same units in normal states:", [(int(h), round(float(contribN[h]), 3)) for h in o[:10]])
