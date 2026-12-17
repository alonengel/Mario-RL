"""Mean activation of hidden units in state groups around pipe 3 / pipe 4."""
import numpy as np

from common import load, SHORT

d = load()
ep, x, q, act, rnd, H, w, rmax, dx = d["ep"], d["x"], d["q"], d["act"], d["rnd"], d["H"], d["w"], d["rmax"], d["dx"]
W9, b9 = w["9.weight"], w["9.bias"]
mq = q.max(1)
G = {
    "p4pipe": (rmax < 905) & (x >= 880) & (x <= 900) & (mq < 15),
    "p4mid": (rmax < 905) & (rmax >= 880) & (x >= 826) & (x < 880) & (mq < 10),
    "p4edge": (rmax < 905) & (rmax >= 880) & (x >= 800) & (x <= 825) & (mq < 10),
    "p3pipe": (rmax <= 724) & (x >= 700) & (x <= 723) & (mq < 10),
    "p3edge": (rmax <= 724) & (x >= 605) & (x <= 615) & (mq < 10),
    "normal": mq > 60,
}
for k, m in G.items():
    g = m & ~rnd
    h = np.bincount(act[g], minlength=12)
    eps = np.unique(ep[m])
    print(f"{k:7s} n={m.sum():5d} eps={list(eps)} greedy: " + ", ".join(f"{SHORT[i]}:{h[i]}" for i in np.argsort(-h)[:5] if h[i]))
    print("         mean Q-max: " + " ".join(f"{SHORT[a]}={np.mean(q[m, a] - mq[m]):.2f}" for a in range(12)))
alive = (H > 0).any(0)
M = {k: H[m].mean(0) for k, m in G.items()}
F = {k: (H[m] > 0).mean(0) for k, m in G.items()}
units = np.flatnonzero(alive)
# units ranked by p4pipe activation
print("\nunit | mean act: " + " ".join(f"{k:>7s}" for k in G) + " | frac active: " + " ".join(f"{k:>6s}" for k in G))
order = units[np.argsort(-(M["p4pipe"][units] + M["p4edge"][units] + M["p3pipe"][units]))]
for h in order[:40]:
    print(f" {h:3d} | " + " ".join(f"{M[k][h]:7.2f}" for k in G) + " | " + " ".join(f"{F[k][h]:6.2f}" for k in G))
