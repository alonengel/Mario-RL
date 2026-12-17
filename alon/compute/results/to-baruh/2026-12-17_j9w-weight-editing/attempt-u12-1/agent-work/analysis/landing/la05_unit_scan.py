"""Scan all live trained units for a landing transient (pooled calls 0-4, valid rows, not stuck).

For every live unit u (recorded hidden > 0 somewhere, not a step-1/2/3 copy unit), try3 pre-activation statistics per
situation set (la03 sets.npz), at ground level (feet row 69-74 at the landing / take-off surface):
  mean of LAND_AH, LAND_AR, PRE, POST1, POST2, K1, K2, K3, RUN; FALL and APEXR (all heights)
  AUC (probability that a random row of set A is above a random row of set B) for LAND vs POST1, LAND vs K1, LAND vs RUN,
  PRE vs K1, PRE vs K2, PRE vs RUN, (PRE+LAND) vs (K1+K2+K3+RUN+POST1)
  clean coverage: share of LAND (and of PRE) rows above the maximum over the 'forbidden' rows
  (K1, K2, K3, RUN, POST1, POST2, STUCK and APEXR rows, all heights, all calls)
Writes out_la05_unit_scan.txt; ranks units by the PRE/LAND vs K/RUN separation.
Usage: python work/analysis/landing/la05_unit_scan.py"""
import numpy as np

from lalib import HERE, CALLS, load

S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
pre = np.concatenate([np.load(HERE / f"cache_{c:03d}.npz")["pre3"] for c in CALLS]).astype(np.float64)
hid_rec = []
for c in CALLS:
    d = load(c, with_state=False)
    hid_rec.append(d["tr"]["hidden"][d["rows"]].astype(np.float32))
hid_rec = np.concatenate(hid_rec)
COPY = {0, 1, 2, 4, 7, 10}
live = [u for u in np.flatnonzero(hid_rec.max(0) > 0) if u not in COPY]
print(f"live trained units: {len(live)}")
st = S["set"]
lev = S["level"]
gl = lev == 0


def m(nm, ground=True):
    r = st == sid[nm]
    return r & gl if ground else r


LAH = m("LAND") & (S["ahp"] == 1)
LAR = m("LAND") & (S["ahp"] == 0)
LAND = m("LAND")
PRE = m("PRE")
POST1, POST2 = m("POST1"), m("POST2")
K1, K2, K3 = m("K1"), m("K2"), m("K3")
RUN = m("RUN")
FALL, APEXR = m("FALL", False), m("APEXR", False)
FORB = (np.isin(st, [sid[k] for k in ("K1", "K2", "K3", "RUN", "POST1", "POST2", "STUCK", "APEXR")]))


def auc(a, b):
    """P(a > b) + 0.5 P(a == b) via ranks."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ties
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    ra = ranks[:len(a)].sum()
    return (ra - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


rows = []
for u in live:
    p = pre[:, u]
    fmax = p[FORB].max()
    r = dict(u=u, LAH=p[LAH].mean(), LAR=p[LAR].mean(), PRE=p[PRE].mean(), POST1=p[POST1].mean(),
             POST2=p[POST2].mean(), K1=p[K1].mean(), K2=p[K2].mean(), K3=p[K3].mean(), RUN=p[RUN].mean(),
             FALL=p[FALL].mean(), APEXR=p[APEXR].mean(),
             a_LP=auc(p[LAND], p[POST1]), a_LK1=auc(p[LAND], p[K1]), a_LR=auc(p[LAND], p[RUN]),
             a_PK1=auc(p[PRE], p[K1]), a_PK2=auc(p[PRE], p[K2]), a_PR=auc(p[PRE], p[RUN]),
             a_W=auc(p[PRE | LAND], p[K1 | K2 | K3 | RUN | POST1]),
             covL=(p[LAND] > fmax).mean(), covP=(p[PRE] > fmax).mean(), fmax=fmax)
    rows.append(r)
lines = [f"pooled valid rows {len(st)}; ground-level sets: LAND_AH {LAH.sum()} LAND_AR {LAR.sum()} PRE {PRE.sum()} "
         f"POST1 {POST1.sum()} POST2 {POST2.sum()} K1 {K1.sum()} K2 {K2.sum()} K3 {K3.sum()} RUN {RUN.sum()}; "
         f"FALL {FALL.sum()} APEXR {APEXR.sum()} (all heights); forbidden rows {FORB.sum()}",
         "AUC = P(row of the first set > row of the second set). cov = share above the max over all forbidden rows.",
         "", "units ranked by AUC (PRE+LAND) vs (K1+K2+K3+RUN+POST1):",
         " unit |  LAH   LAR   PRE POST1 POST2    K1    K2    K3   RUN  FALL APEXR | aLP  aLK1 aLR  aPK1 aPK2 aPR  aW  | covL covP  fmax"]
for r in sorted(rows, key=lambda r: -r["a_W"]):
    lines.append(f" {r['u']:4d} | " + " ".join(f"{r[k]:5.1f}" for k in ("LAH", "LAR", "PRE", "POST1", "POST2", "K1", "K2",
                                                                    "K3", "RUN", "FALL", "APEXR"))
                 + " | " + " ".join(f"{r[k]:4.2f}" for k in ("a_LP", "a_LK1", "a_LR", "a_PK1", "a_PK2", "a_PR", "a_W"))
                 + f" | {r['covL']:4.2f} {r['covP']:4.2f} {r['fmax']:5.1f}")
lines.append("\nunits ranked by AUC LAND vs POST1 (a landing transient on the ground):")
for r in sorted(rows, key=lambda r: -r["a_LP"])[:15]:
    lines.append(f"  u{r['u']:3d} aLP {r['a_LP']:.3f} aLK1 {r['a_LK1']:.3f} aLR {r['a_LR']:.3f} LAND {0.5 * (r['LAH'] + r['LAR']):6.2f} "
                 f"POST1 {r['POST1']:6.2f} RUN {r['RUN']:6.2f}")
lines.append("\nunits ranked by AUC PRE vs K1 (falling vs rising near the ground):")
for r in sorted(rows, key=lambda r: -r["a_PK1"])[:15]:
    lines.append(f"  u{r['u']:3d} aPK1 {r['a_PK1']:.3f} aPK2 {r['a_PK2']:.3f} aPR {r['a_PR']:.3f} PRE {r['PRE']:6.2f} K1 {r['K1']:6.2f} "
                 f"K2 {r['K2']:6.2f} RUN {r['RUN']:6.2f}")
txt = "\n".join(lines)
print(txt)
(HERE / "out_la05_unit_scan.txt").write_text(txt, encoding="utf-8")
np.save(HERE / "live_units.npy", np.array(live))
