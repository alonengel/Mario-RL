"""Among states where unit 122 is active (>2), which unit pre-activations separate the x~1500 approach
(x 1480-1530) from goomba 1 (x 200-340) and from the pipe-3/4 pair (x 735-905)?"""
import numpy as np

from common import CUR, load_net, qh, trace

w = load_net(CUR)
Z, X, H = [], [], []
for call in (0, 1, 2):
    t = trace(call)
    q, h, z = qh(w, t["feat"])
    ok = t["exact"] & (h[:, 122] > 2)
    Z.append(z[ok])
    X.append(t["x_before"][ok])
    H.append(h[ok])
Z, X, H = map(np.concatenate, (Z, X, H))
tg = (X >= 1480) & (X < 1530)
g1 = (X >= 200) & (X < 340)
p34 = (X >= 735) & (X < 905)
print("n target", tg.sum(), "goomba1", g1.sum(), "p34", p34.sum())
lo_t = Z[tg].min(0)
hi_o = np.maximum(Z[g1].max(0), Z[p34].max(0))
sep = lo_t - hi_o
o = np.argsort(-sep)[:12]
print("unit  target_min target_med | goomba1 max med | p34 max med | sep")
for u in o:
    print(f"{u:4d}  {lo_t[u]:7.2f} {np.median(Z[tg, u]):7.2f} | {Z[g1, u].max():7.2f} {np.median(Z[g1, u]):7.2f} | "
          f"{Z[p34, u].max():7.2f} {np.median(Z[p34, u]):7.2f} | {sep[u]:6.2f}")
# reverse: units high at goomba1 (with 122 on) and low at target
hi_g = Z[g1].min(0)
sep2 = hi_g - Z[tg].max(0)
o2 = np.argsort(-sep2)[:8]
print("\nunits higher at goomba 1 than at the 1500 target (min goomba1 - max target):")
for u in o2:
    print(f"{u:4d}  goomba1 min {hi_g[u]:7.2f} med {np.median(Z[g1, u]):7.2f} | target max {Z[tg, u].max():7.2f} | sep {sep2[u]:6.2f}")
