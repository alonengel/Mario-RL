"""Step 3: activity of the 67 alive hidden units by jump phase (GROUND / UP / DOWN / LAND) and regime.
LAND = DOWN row whose next picture is GROUND (the landing happens during that decision).
Statistics only (rates, means, rank-based AUC); no fitted model.
Writes units_phase.txt and units_phase.npz."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, ROOT, load_trace, load_weights  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
lab = np.load(OUT / "labels.npz")
alive = np.load(ROOT / "work" / "alive_units.npy")
W9 = load_weights(ROOT / "base.npz")["9.weight"]
ph, valid, land = lab["phase"], lab["valid"], lab["land"]
h = t["hidden"].astype(np.float32)
qmax = t["q"].max(1)
ep = t["episode"]
stuck = np.isin(ep, [3, 4, 15, 24, 28])
lines = []


def P(s=""):
    lines.append(s)
    print(s)


def auc(a, b):
    """P(a > b) + 0.5 P(a == b) for random pairs (rank statistic)."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    # average ranks for ties
    i = 0
    r = np.arange(1, len(allv) + 1, dtype=float)
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    ranks[order] = r
    ra = ranks[:len(a)].sum()
    return (ra - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


regimes = {
    "ALL": valid,
    "HIGH (Qmax>20)": valid & (qmax > 20),
    "LOW (Qmax<=20)": valid & (qmax <= 20),
}
res = {}
for rname, base in regimes.items():
    G, U, D, Lnd = base & (ph == 0), base & (ph == 1), base & (ph == 2), base & land
    P(f"=== {rname}: rows GROUND {G.sum()}  UP {U.sum()}  DOWN {D.sum()}  LAND {Lnd.sum()}")
    rows = []
    for u in alive:
        hu = h[:, u]
        fr = [np.mean(hu[m] > 0) if m.any() else np.nan for m in (G, U, D, Lnd)]
        mn = [hu[m].mean() if m.any() else np.nan for m in (G, U, D, Lnd)]
        a_du = auc(hu[D], hu[U])
        a_dg = auc(hu[D], hu[G])
        rows.append((u, fr, mn, a_du, a_dg))
    res[rname] = rows
    # rank by min(AUC D>U, AUC D>G) (both > 0.5 means DOWN rows tend to have higher activation)
    rows_s = sorted(rows, key=lambda r: -min(r[3], r[4]))
    P(" unit | fire rate G    U     D   LAND | mean act G     U      D    LAND | AUC D>U D>G")
    for u, fr, mn, a1, a2 in rows_s[:14]:
        P(f" {u:4d} | {fr[0]:5.2f} {fr[1]:5.2f} {fr[2]:5.2f} {fr[3]:5.2f} | {mn[0]:6.2f} {mn[1]:6.2f} {mn[2]:6.2f} "
          f"{mn[3]:6.2f} | {a1:4.2f} {a2:4.2f}")
    P(" ... lowest (DOWN rows LOWER than both):")
    for u, fr, mn, a1, a2 in sorted(rows, key=lambda r: max(r[3], r[4]))[:8]:
        P(f" {u:4d} | {fr[0]:5.2f} {fr[1]:5.2f} {fr[2]:5.2f} {fr[3]:5.2f} | {mn[0]:6.2f} {mn[1]:6.2f} {mn[2]:6.2f} "
          f"{mn[3]:6.2f} | {a1:4.2f} {a2:4.2f}")
    P()
# full table for ALL regime, all 67 units (sorted by unit)
P("=== full table (ALL rebuilt rows): unit fireG fireU fireD fireLAND meanG meanU meanD meanLAND AUC(D>U) AUC(D>G)")
for u, fr, mn, a1, a2 in sorted(res["ALL"], key=lambda r: r[0]):
    P(f" {u:4d} {fr[0]:5.2f} {fr[1]:5.2f} {fr[2]:5.2f} {fr[3]:5.2f}  {mn[0]:6.2f} {mn[1]:6.2f} {mn[2]:6.2f} {mn[3]:6.2f}"
      f"  {a1:4.2f} {a2:4.2f}")
(OUT / "units_phase.txt").write_text("\n".join(lines), encoding="utf-8")
