"""Design a thresholded 'stuck' unit from the pre-activations of units 349 and 367 (statistics only)."""
import numpy as np

t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
Fe = np.load("work/feats_000.npy")
w = dict(np.load("base.npz"))
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
H = np.maximum(Fe @ W7.T + b7, 0)
q0 = H @ W9.T + b9
maxq = q0.max(1)
hasA = np.isin(act, [2, 4, 5, 7, 9])
pre = Fe @ (W7[349] + W7[367]) + b7[349] + b7[367]
stuck = maxq < 5
release = (~hasA) & (maxq >= 20) & ~rnd
normal = maxq >= 50
for name, m in [("stuck", stuck), ("release", release), ("normal", normal), ("mid 5-50", (maxq >= 5) & (maxq < 50))]:
    print("%-9s n=%5d pre pct 1/5/50/95/99/max:" % (name, m.sum()), np.round(np.percentile(pre[m], [1, 5, 50, 95, 99, 100]), 1))

dead = np.flatnonzero(~(H > 0).any(0))
print("dead units available:", len(dead), "e.g.", dead[:10])

for T, al in [(8, 0.5), (10, 0.5), (10, 0.7), (12, 0.7)]:
    hn = np.maximum(pre - T, 0)
    q1 = q0.copy()
    q1[:, 4] += al * hn
    g0, g1 = q0.argmax(1), q1.argmax(1)
    print("T=%d alpha=%.1f: stuck->RAB %.1f%% | changed: stuck %.1f%%, mid %.1f%%, normal %.2f%%, release-decisions %.2f%%" % (
        T, al, np.mean(g1[stuck] == 4) * 100, np.mean(g0[stuck] != g1[stuck]) * 100,
        np.mean((g0 != g1)[(maxq >= 5) & (maxq < 50)]) * 100, np.mean((g0 != g1)[normal]) * 100,
        np.mean((g0 != g1)[release]) * 100))
    m = (g0 != g1) & (maxq >= 20)
    if m.sum():
        pairs = {}
        for a, b in zip(g0[m], g1[m]):
            pairs[(names[a], names[b])] = pairs.get((names[a], names[b]), 0) + 1
        print("    changes with maxQ>=20:", m.sum(), sorted(pairs.items(), key=lambda kv: -kv[1])[:6],
              " x:", np.unique(xb[m] // 100 * 100, return_counts=True))
