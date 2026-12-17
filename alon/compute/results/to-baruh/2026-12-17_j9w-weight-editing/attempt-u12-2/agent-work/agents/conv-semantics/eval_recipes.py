"""Evaluate the hand-built detector recipes on recorded states + offline Q check with a proposed W9 column."""
import numpy as np
from deteval import data, activation, report, NAMES

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = data()
F = d["feat"].astype(np.float32)
W7, b7, W9, b9 = d["W7"], d["b7"], d["W9"], d["b9"]
x, ep, sx, camv = d["x_before"], d["episode"], d["sx"], d["camv"]
H0 = d["hidden"].astype(np.float32)
# baseline Q recomputed from features (exact rows match trace)
Hb = np.maximum(F @ W7.T + b7, 0)
Qb = Hb @ W9.T + b9
gb = Qb.argmax(1)
print("baseline recomputed greedy == trace greedy (non-random rows):",
      (gb == d["q"].argmax(1)).mean().round(4))

U_STUCK = 255
old = F @ W7[U_STUCK]  # old dead-row feature contribution (kept)
print(f"unit {U_STUCK} old row contribution: mean {old.mean():+.2f} std {old.std():.2f} min {old.min():+.2f} max {old.max():+.2f}")

# Recipe 1: STUCK_AT_TALL_PIPE = relu(f2538 + f2530 + f1214 - 12 + old_row)
terms1 = [(2538, 1.0), (2530, 1.0), (1214, 1.0)]
h1, pre1 = activation(U_STUCK, terms1, -12.0)
on1 = report("STUCK_AT_TALL_PIPE (unit 255): +1*f2538 +1*f2530 +1*f1214, bias -12", h1)

# offline Q check: W9 column of the unit set to 0 except R+A+B = +2.0
for dw in (2.0,):
    W9n = W9.copy()
    W9n[:, U_STUCK] = 0.0
    W9n[4, U_STUCK] = dw
    Hn = Hb.copy()
    Hn[:, U_STUCK] = h1
    Qn = Hn @ W9n.T + b9
    gn = Qn.argmax(1)
    ch = gn != gb
    print(f"\n--- offline check W9[R+A+B,{U_STUCK}]={dw}: greedy action changes in {ch.sum()} / {len(gb)} states")
    for lo, hi in [(0, 450), (450, 600), (600, 640), (640, 700), (700, 730), (730, 800), (800, 860), (860, 920), (920, 3200)]:
        m = (x >= lo) & (x < hi)
        if m.sum():
            print(f"   x {lo:4d}-{hi:4d}: n={m.sum():5d} changed={ch[m].sum():5d} ({ch[m].mean():.2f})")
    print("   changed from -> to (top):")
    pairs = {}
    for a, b in zip(gb[ch], gn[ch]):
        pairs[(a, b)] = pairs.get((a, b), 0) + 1
    for (a, b), n in sorted(pairs.items(), key=lambda t: -t[1])[:10]:
        print(f"     {NAMES[a]:6s} -> {NAMES[b]:6s}: {n}")
    m = (sx <= 6)
    print(f"   pinned states: R+A+B chosen before {np.mean(gb[m] == 4):.3f} after {np.mean(gn[m] == 4):.3f}")
    m = (x >= 700) & (x <= 723) & (camv == 0)
    print(f"   blocked at pipe 3 (static): R+A+B before {np.mean(gb[m] == 4):.3f} after {np.mean(gn[m] == 4):.3f} (n={m.sum()})")
    m = (Qb.max(1) > 40)
    print(f"   normal-regime states (Qmax>40): changed {ch[m].sum()} of {m.sum()}")
    # margins in pinned states: Q[R+A+B] - max other after edit
    m = sx <= 6
    other = np.delete(Qn[m], 4, axis=1).max(1)
    marg = Qn[m, 4] - other
    print(f"   pinned: margin of R+A+B after edit: p5 {np.percentile(marg, 5):+.2f} p50 {np.median(marg):+.2f}")
    other = np.delete(Qb[m], 4, axis=1).max(1)
    marg0 = Qb[m, 4] - other
    print(f"   pinned: margin of R+A+B before edit: p5 {np.percentile(marg0, 5):+.2f} p50 {np.median(marg0):+.2f} p95 {np.percentile(marg0, 95):+.2f}")
np.save(__import__("common").ME / "h_stuck.npy", h1)
