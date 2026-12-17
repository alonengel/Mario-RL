"""Units (pre-activation z) that separate the x~1500 approach decisions (where a jump is wanted) from all goomba-1
decisions (x 200-340) and from the pipe-3/4 region. Prints per unit: min over target, max over goomba-1 states,
max over the whole rest of the traces with x<1400 (exact rows)."""
import numpy as np

from common import CUR, load_net, qh, trace

w = load_net(CUR)
TARGET = {(1, 2): (203, 207), (2, 20): (206, 210), (1, 26): (227, 230), (1, 28): (203, 206), (0, 2): (382, 386)}
Z, X, T = [], [], []
for call in (0, 1, 2):
    t = trace(call)
    q, h, z = qh(w, t["feat"])
    tg = np.zeros(len(z), bool)
    for (c, e), (s0, s1) in TARGET.items():
        if c == call:
            tg |= (t["episode"] == e) & (t["step"] >= s0) & (t["step"] <= s1)
    ok = t["exact"]
    Z.append(z[ok])
    X.append(t["x_before"][ok])
    T.append(tg[ok])
Z, X, T = map(np.concatenate, (Z, X, T))
g1 = (X >= 200) & (X < 340)
rest = (X < 1400) & ~g1
print("target n", T.sum(), "goomba1 n", g1.sum(), "rest n", rest.sum())
tmin = Z[T].min(0)
tmed = np.median(Z[T], 0)
g1max = Z[g1].max(0)
rmax = Z[rest].max(0)
sep = tmin - np.maximum(g1max, rmax)
o = np.argsort(-sep)[:15]
print("unit  target_min target_med  goomba1_max  rest_max  margin")
for u in o:
    print(f"{u:4d}  {tmin[u]:8.2f} {tmed[u]:8.2f}   {g1max[u]:8.2f}  {rmax[u]:8.2f}  {sep[u]:7.2f}")
print("\nunits 122, 129, 139, 15, 93:")
for u in (122, 129, 139, 15, 93):
    print(f"{u:4d}  {tmin[u]:8.2f} {tmed[u]:8.2f}   {g1max[u]:8.2f}  {rmax[u]:8.2f}  {sep[u]:7.2f}")
np.save("work/agents2/late-enemies/target1500_mask_info.npy", np.array([T.sum()]))
