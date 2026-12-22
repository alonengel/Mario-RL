"""Candidate 'pit in the next column' units from bottom-row features: activity on the stair top (by x), at ordinary pits, with no pit
(standing, touching down, landed, air), and on frozen standing maps.  Calls 5-8."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
SS, XX = [], []
for call in (5, 6, 7, 8):
    t, r = load_trace(call)
    s, valid = stacks(t)
    k = np.flatnonzero(valid & (t["step"] < 450))
    SS.append(s[k]); XX.append(t["x_before"][k])
S = np.concatenate(SS); X = np.concatenate(XX); del SS
ok = np.array([all((S[i, f] == 3).sum() == 1 for f in range(4)) for i in range(len(S))])
S, X = S[ok], X[ok]
pos = np.array([[np.argwhere(S[i, f] == 3)[0] for f in range(4)] for i in range(len(S))])
r0, r1, r2, r3 = pos[:, :, 0].T; mc = pos[:, 3, 1]
P = S[:, 3]
gr = np.array([(r3[i] + 1 <= 12 and P[i][r3[i] + 1, mc[i]] == 1) for i in range(len(S))])
pitcol = (P[:, 11, :] == 0) & (P[:, 12, :] == 0)
pitany = ((S[:, :, 11, :] == 0) & (S[:, :, 12, :] == 0)).any(axis=(1, 2))
first = np.where(pitcol.any(1), pitcol.argmax(1), 99); dx = np.where(first < 99, first - mc, 99)
c6 = np.concatenate([feats(w, S[a:a + 5000])[0][:, :, 6, :] for a in range(0, len(S), 5000)])      # bottom cell row only
fz = np.load("work/freeze.npz"); f3, fcol, frow, fmaps = fz["c3"].astype(np.float32), fz["mcol"], fz["mrow"], fz["maps"]
designs = {"E1: 62@(6,4)": ({(62, 4): 1.0}, 0.3), "E2: 62@(6,4)+24@(6,5)": ({(62, 4): 1.0, (24, 5): 1.0}, 0.5), "E3: 62@(6,4)+24@(6,5)+58@(6,4)": ({(62, 4): 1.0, (24, 5): 1.0, (58, 4): 1.0}, 0.5),
           "E4: 62@(6,4)+58@(6,4)": ({(62, 4): 1.0, (58, 4): 1.0}, 0.5)}
top = (r3 == 6) & (r2 == 6) & (X >= 2400) & (X <= 2446)
ordz = X < 1500
classes = [("no pit: stand gnd", ~pitany & gr & (r3 == 10) & (r2 == 10) & (r1 == 10)), ("no pit: touch-down", ~pitany & gr & (r3 == 10) & (r2 < 10)), ("no pit: landed 1 ago", ~pitany & gr & (r3 == 10) & (r2 == 10) & (r1 < 10)),
           ("no pit: air rising", ~pitany & ~gr & (r2 > r3)), ("no pit: air falling", ~pitany & ~gr & (r2 < r3)), ("no pit: elevated stand", ~pitany & gr & (r3 < 10) & (r2 == r3)),
           ("ord pit gnd dx1", ordz & gr & (r3 == 10) & (dx == 1)), ("ord pit gnd dx2", ordz & gr & (r3 == 10) & (dx == 2)), ("ord pit gnd dx3", ordz & gr & (r3 == 10) & (dx == 3)), ("ord pit gnd dx4-6", ordz & gr & (r3 == 10) & (dx >= 4) & (dx <= 6)),
           ("ord pit air dx<=1 rising", ordz & ~gr & (dx <= 1) & (r2 > r3)), ("ord pit air dx<=1 falling", ordz & ~gr & (dx <= 1) & (r2 < r3)), ("ord pit air dx2-4", ordz & ~gr & (dx >= 2) & (dx <= 4)),
           ("pit behind only (dx<0)", (dx < 0)),
           ("stair top x2400-2423", top & (X <= 2423)), ("stair top x2424-2434", top & (X >= 2424) & (X <= 2434)), ("stair top x2435-2442", top & (X >= 2435) & (X <= 2442)), ("stair top x2443-2446", top & (X >= 2443)),
           ("stairs zone, rows 7-9 on steps", (X >= 2360) & (X <= 2420) & gr & (r3 >= 7) & (r3 <= 9))]
for name, (wts, th) in designs.items():
    a = np.maximum(sum(wt * c6[:, k, C] for (k, C), wt in wts.items()) - th, 0)
    fa = np.maximum(sum(wt * f3[:, k, 6, C] for (k, C), wt in wts.items()) - th, 0)
    print(f"\n{name} (theta {th}): frozen standing maps active {int((fa > 0).sum())}/{len(fa)}")
    for cn, m in classes:
        if m.sum() < 5: continue
        print(f"   {cn:28s} n={int(m.sum()):5d} P(active) {np.mean(a[m] > 0):.3f} mean {a[m].mean():.2f}")
