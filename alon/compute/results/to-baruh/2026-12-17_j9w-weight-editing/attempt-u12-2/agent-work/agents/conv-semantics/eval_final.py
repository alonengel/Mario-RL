"""Final hand-designed recipes: STUCK (255), RELEASE2 (3, inhibited by S3), CAM_STATIC (413), PIT (344).
Reports firing statistics and offline greedy-action changes for the recommended W9 columns."""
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
S3_TERMS = [(2538, 1.0), (2530, 1.0), (1214, 1.0)]
STUCK = (255, S3_TERMS, -12.0)
RELEASE2 = (3, [(2392, 1.0), (2538, -0.25), (2530, -0.25), (1214, -0.25)], -2.0)
FLAT = [c * 49 + 42 + k for c in (54, 15) for k in range(1, 7)]
CAM_STATIC = (413, [(f, -1.0) for f in FLAT], 11.0)
PIT = (344, [(338, 1.0), (339, 1.0)], -2.5)  # ch6 r6 c2, ch6 r6 c3 (tentative)
acts = {}
for name, (u, terms, bias) in [("STUCK", STUCK), ("RELEASE2", RELEASE2), ("CAM_STATIC", CAM_STATIC), ("PIT", PIT)]:
    h, _ = activation(u, terms, bias)
    acts[name] = (u, h)
    if name != "STUCK":
        report(f"{name} (unit {u}) terms={[(f, w) for f, w in terms][:4]}{'...' if len(terms) > 4 else ''} bias={bias}", h)
# pit detail
pa = d["pit_ahead"]
hP = acts["PIT"][1]
scr = camv >= 12
print(f"\nPIT: on in pit_ahead {np.mean(hP[pa] > 0.5):.2f} (n={pa.sum()}), on in other scrolling states {np.mean(hP[scr & ~pa] > 0.5):.3f} (n={(scr & ~pa).sum()})")


def apply(cols):
    W9n, Hn = W9.copy(), Hb.copy()
    for name, col in cols.items():
        u, h = acts[name]
        W9n[:, u] = 0.0
        for a, v in col.items():
            W9n[a, u] = v
        Hn[:, u] = h
    Qn = Hn @ W9n.T + b9
    return Qn.argmax(1), Qn


app = (ph == 4) & (pdist >= 9) & (pdist <= 90) & (sx >= 60)
atp = (ph == 4) & (pdist >= -4) & (pdist <= 8) & (sx >= 60)
for label, cols in [("STUCK only", {"STUCK": {4: 2.0}}),
                    ("STUCK + RELEASE2", {"STUCK": {4: 2.0}, "RELEASE2": {3: 2.0}})]:
    gn, Qn = apply(cols)
    ch = gn != gb
    print(f"\n=== {label}: greedy changes {ch.sum()} / {len(gb)}")
    for lo, hi in [(0, 450), (450, 560), (560, 600), (600, 640), (640, 700), (700, 730), (730, 800), (800, 860), (860, 900), (900, 3200)]:
        m = (x >= lo) & (x < hi)
        print(f"   x {lo:4d}-{hi:4d}: n={m.sum():5d} changed={ch[m].sum():5d}  new top: " +
              ", ".join(f"{NAMES[a]}:{int((gn[m] == a).sum())}" for a in np.argsort(-np.bincount(gn[m], minlength=12))[:3]))
    print(f"   pinned: R+A+B {np.mean(gb[sx <= 6] == 4):.3f} -> {np.mean(gn[sx <= 6] == 4):.3f}")
    print(f"   approach pd 9..90 (n={app.sum()}): R+B {np.mean(gb[app] == 3):.2f} -> {np.mean(gn[app] == 3):.2f}; any-A {np.mean(np.isin(gb[app], [2, 4, 5, 7, 9])):.2f} -> {np.mean(np.isin(gn[app], [2, 4, 5, 7, 9])):.2f}")
    print(f"   at pipe pd -4..8 (n={atp.sum()}): R+A+B {np.mean(gb[atp] == 4):.2f} -> {np.mean(gn[atp] == 4):.2f}")
    m = Qb.max(1) > 40
    print(f"   normal regime (Qmax>40): changed {(ch & m).sum()} of {m.sum()}")
    by_ep = {int(e): int((ch & (ep == e)).sum()) for e in np.unique(ep) if (ch & (ep == e)).sum()}
    print("   changes by episode:", by_ep)
