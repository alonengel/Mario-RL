"""Evaluate STUCK (unit 255) + optional RELEASE (unit 3) detectors together; offline greedy-action changes."""
import numpy as np
from deteval import data, activation, report, NAMES

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = data()
F = d["feat"].astype(np.float32)
W7, b7, W9, b9 = d["W7"], d["b7"], d["W9"], d["b9"]
x, ep, sx, camv, pdist, ph = d["x_before"], d["episode"], d["sx"], d["camv"], d["pipe_dist"], d["pipe_h"]
Hb = np.maximum(F @ W7.T + b7, 0)
Qb = Hb @ W9.T + b9
gb = Qb.argmax(1)
U_S, U_R = 255, 3
print(f"unit {U_R} old row contribution: mean {(F @ W7[U_R]).mean():+.2f} std {(F @ W7[U_R]).std():.2f} max {(F @ W7[U_R]).max():+.2f}")
hS, _ = activation(U_S, [(2538, 1.0), (2530, 1.0), (1214, 1.0)], -12.0)
hR, _ = activation(U_R, [(2392, 1.0)], -2.0)
report("RELEASE (unit 3): +1*f2392 (ch48 r5 c5), bias -2", hR)
# margin needed for R+B in approach states
app = (ph == 4) & (pdist >= 9) & (pdist <= 90) & (sx >= 60)
need = np.delete(Qb[app], 3, axis=1).max(1) - Qb[app, 3]
print(f"\napproach states to 4-tile pipes (pd 9..90, sx>=60): n={app.sum()}; Q[best other]-Q[R+B]: p50 {np.median(need):.2f} p90 {np.percentile(need, 90):.2f} max {need.max():.2f}; hR p10 {np.percentile(hR[app], 10):.2f} p50 {np.median(hR[app]):.2f}")
print("   base greedy in these states:", {NAMES[a]: int((gb[app] == a).sum()) for a in range(12) if (gb[app] == a).sum()})


def apply(wS, wR):
    W9n = W9.copy()
    Hn = Hb.copy()
    W9n[:, U_S] = 0.0
    W9n[4, U_S] = wS
    Hn[:, U_S] = hS
    if wR is not None:
        W9n[:, U_R] = 0.0
        W9n[3, U_R] = wR
        Hn[:, U_R] = hR
    Qn = Hn @ W9n.T + b9
    return Qn.argmax(1), Qn


for wS, wR in ((2.0, None), (2.0, 2.0)):
    gn, Qn = apply(wS, wR)
    ch = gn != gb
    print(f"\n=== W9[R+A+B,{U_S}]={wS}, W9[R+B,{U_R}]={wR}: greedy changes {ch.sum()}")
    for lo, hi in [(0, 450), (450, 560), (560, 600), (600, 640), (640, 700), (700, 730), (730, 800), (800, 860), (860, 900), (900, 3200)]:
        m = (x >= lo) & (x < hi)
        print(f"   x {lo:4d}-{hi:4d}: n={m.sum():5d} changed={ch[m].sum():5d}  new greedy top: " +
              ", ".join(f"{NAMES[a]}:{int((gn[m] == a).sum())}" for a in np.argsort(-np.bincount(gn[m], minlength=12))[:3]))
    m = app
    print(f"   approach pd 9..90: R+B chosen before {np.mean(gb[m] == 3):.2f} after {np.mean(gn[m] == 3):.2f}; any-A action before {np.mean(np.isin(gb[m], [2, 4, 5, 7, 9])):.2f} after {np.mean(np.isin(gn[m], [2, 4, 5, 7, 9])):.2f}")
    m = (ph == 4) & (pdist >= -4) & (pdist <= 8) & (sx >= 60)
    print(f"   at pipe pd -4..8 (n={m.sum()}): R+A+B before {np.mean(gb[m] == 4):.2f} after {np.mean(gn[m] == 4):.2f}; R+B after {np.mean(gn[m] == 3):.2f}")
    m = (Qb.max(1) > 40)
    print(f"   normal regime (Qmax>40): changed {ch[m].sum()} of {m.sum()}; by x: " +
          ", ".join(f"{lo}-{hi}:{int((ch & m & (x >= lo) & (x < hi)).sum())}" for lo, hi in [(0, 450), (450, 600), (600, 800), (800, 1000), (1000, 3200)]))
