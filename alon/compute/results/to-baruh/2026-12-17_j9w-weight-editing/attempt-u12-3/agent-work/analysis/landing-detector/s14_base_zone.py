"""Pipe-base zone (Mario on the ground level within 30 px left of a tall-pipe face: x in [P-30, P+2] for P = 594, 722,
898): category counts, screen position, regimes; per-feature AUCs LAND/FG vs UP1-4 and G3+ inside the zone.
Statistics only."""
import numpy as np
from ld_common import load, categories, positions, levels, auc_matrix, fname, HERE

d = load(hidden=False)
C = categories(d)
P = positions(d)
L = levels(d)
F = d["F"]
x = d["x"]
zone = np.zeros(len(x), bool)
for p in (594, 722, 898):
    zone |= (x >= p - 30) & (x <= p + 2)
zone &= L["GND"]
lines = []


def out(s=""):
    lines.append(s)
    print(s)


for pn in ["SC", "LEFT", "EDGE"]:
    z = zone & P[pn]
    out(f"base zone & {pn}: " + " ".join(f"{k}:{int((C[k] & z).sum())}" for k in ["LAND", "FG", "G2", "DOWNmid", "UP1-4", "UP5+", "G3+"]))
    out("   m values: " + str(np.percentile(d["m"][z], [0, 10, 50, 90, 100]) if z.sum() else "-"))
z = zone & (P["SC"] | P["LEFT"])
z = zone & P["SC"]
S = {k: np.flatnonzero(C[k] & z) for k in ["LAND", "FG", "UP1-4", "G3+"]}
for tn in ["LAND", "FG"]:
    a1 = auc_matrix(F[S[tn]], F[S["UP1-4"]])
    a2 = auc_matrix(F[S[tn]], F[S["G3+"]])
    mn = np.minimum(a1, a2)
    o = np.argsort(-mn)[:15]
    out(f"\n{tn} (n={len(S[tn])}) vs UP1-4 (n={len(S['UP1-4'])}) and G3+ (n={len(S['G3+'])}) in the SC base zone; "
        f"top features by min AUC: " + " ".join(f"{fname(j)}:{a1[j]:.2f}/{a2[j]:.2f}" for j in o))
    mx = np.maximum(a1, a2)
    o = np.argsort(mx)[:10]
    out(f"  lower in {tn}: " + " ".join(f"{fname(j)}:{a1[j]:.2f}/{a2[j]:.2f}" for j in o))
(HERE / "s14_base_zone.txt").write_text("\n".join(lines), encoding="utf-8")
