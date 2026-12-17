"""Unit decomposition of the A-preference in the gap (current network, unique rows).
Groups at matched x (670..692):
  RISE1  : first decision after a take-off in the gap (want: keep A)
  FALLp  : falling, A released before, h <= 25  (want: no A; the network often presses here = wasted press)
  LANDF  : landing with A free (want: press)       LANDH: landing with A held (want: release)
For each alive unit: mean activation per group and mean contribution to D = Q[R+A+B] - Q[noop]
(h_u * (W9[4,u]-W9[0,u])) per group, sorted by the RISE1-FALLp contribution difference."""
import numpy as np

from common import HAS_A, ME, NETS, load_net, qfrom

d = np.load(ME / "unitclass.npz", allow_pickle=True)
w2 = load_net(NETS[2])
W9 = w2["9.weight"]
Z, X, H, C, P = d["Z"], d["X"], d["H"], d["C"], d["P"]
Hh = np.maximum(Z, 0)
Q = qfrom(w2, Z)
lo, hi = 670, 692
G = {
    "RISE1": (C == "RISE1") & (X >= lo) & (X <= hi),
    "FALLp": (C == "FALL") & ~P & (H <= 25) & (X >= lo) & (X <= hi),
    "FALLh": (C == "FALL") & P & (H <= 25) & (X >= lo) & (X <= hi),
    "LANDF": (C == "LANDF") & (X >= 660) & (X <= hi),
    "LANDH": (C == "LANDH") & (X >= 680) & (X <= 702),
    "RISE2": (C == "RISE2") & (X >= lo) & (X <= 700),
}
for g, m in G.items():
    D = Q[m, 4] - Q[m, 0]
    dA = Q[m][:, HAS_A].max(1) - Q[m][:, ~HAS_A].max(1)
    print(f"{g:6s} n={m.sum():3d} x mean {X[m].mean():6.1f}  h mean {np.nanmean(H[m]):5.1f}   "
          f"D=Q[Rab]-Q[n] mean {D.mean():+6.2f}  dA mean {dA.mean():+6.2f} (A-greedy {100 * (dA > 0).mean():.0f}%)")
coef = W9[4] - W9[0]
alive = np.flatnonzero((Hh > 0).mean(0) > 0.02)
rows = []
for u in alive:
    act = {g: Hh[m, u].mean() for g, m in G.items()}
    con = {g: act[g] * coef[u] for g in G}
    rows.append((con["RISE1"] - con["FALLp"], u, act, con))
rows.sort(key=lambda r: r[0])
print("\nunit  coef(Rab-n) | act: " + " ".join(f"{g:>6s}" for g in G) + " | contrib RISE1-FALLp")
for diff, u, act, con in rows:
    if abs(diff) < 0.15 and max(abs(v) for v in con.values()) < 0.5:
        continue
    print(f"{u:4d}  {coef[u]:+.3f}     | " + " ".join(f"{act[g]:6.1f}" for g in G) + f" | {diff:+6.2f}")
