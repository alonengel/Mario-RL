"""Decompose z122 = W7[122].feat + b into contributions per conv (row, col) cell (summed over channels) and per
channel, averaged over three groups: the x~1500 approach targets, goomba-1 states with h122>5, and p3/p4 air states
with h122>2. Shows what drives unit 122 in each place."""
import numpy as np

from common import CUR, load_net, qh, trace

w = load_net(CUR)
W = w["7.weight"][122]
TARGET = {(1, 2): (204, 207), (2, 20): (208, 210), (1, 26): (229, 230), (1, 28): (204, 206), (0, 2): (384, 386)}
groups = {"t1500": [], "g1": [], "p34": [], "x1400_1490": []}
for call in (0, 1, 2):
    t = trace(call)
    q, h, z = qh(w, t["feat"])
    for i in np.flatnonzero(t["exact"]):
        x = t["x_before"][i]
        tg = any(c == call and t["episode"][i] == e and s0 <= t["step"][i] <= s1 for (c, e), (s0, s1) in TARGET.items())
        if tg:
            groups["t1500"].append(t["feat"][i])
        elif 240 <= x < 330 and h[i, 122] > 5:
            groups["g1"].append(t["feat"][i])
        elif 735 <= x < 810 and h[i, 122] > 2:
            groups["p34"].append(t["feat"][i])
        elif 1400 <= x < 1490:
            groups["x1400_1490"].append(t["feat"][i])
M = {k: np.mean(v, 0) for k, v in groups.items()}
print({k: len(v) for k, v in groups.items()})
for k, m in M.items():
    contrib = (W * m).reshape(64, 7, 7)
    print(f"\n{k}: z122 mean {contrib.sum() + w['7.bias'][122]:.1f}")
    cell = contrib.sum(0)
    print("  per cell (row x col):")
    for r in range(7):
        print("   " + " ".join(f"{cell[r, c]:6.1f}" for c in range(7)))
    ch = contrib.sum((1, 2))
    o = np.argsort(-np.abs(ch))[:8]
    print("  top channels: " + ", ".join(f"ch{c} {ch[c]:+.1f}" for c in o))
# difference target - g1 per feature
d = (M["t1500"] - M["g1"]) * W
o = np.argsort(-d)[:15]
print("\nfeatures with the largest (target - g1) contribution to z122:")
for f in o:
    print(f"  f{f} ch{f // 49} r{(f % 49) // 7} c{f % 7}: W {W[f]:+.3f} feat t1500 {M['t1500'][f]:.2f} g1 {M['g1'][f]:.2f} p34 {M['p34'][f]:.2f} pre1500 {M['x1400_1490'][f]:.2f}")
