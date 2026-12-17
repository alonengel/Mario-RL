"""Close look at one conv channel (default 24): per cell, means per category and rank AUCs LAND vs must-not-fire sets,
in each position/level condition. Statistics only.  usage: python s7_channel.py [CHANNEL]"""
import sys
import numpy as np
from ld_common import load, categories, positions, levels, auc_matrix, HERE

ch = int(sys.argv[1]) if len(sys.argv) > 1 else 24
d = load(hidden=False)
C = categories(d)
P = positions(d)
L = levels(d)
F = d["F"][:, ch * 49:(ch + 1) * 49].astype(np.float32)
uk = d["uk"]
lines = []


def out(s=""):
    lines.append(s)
    print(s)


for pn, ln in [("SC", "GND"), ("SC", "ELEV"), ("LEFT", "GND"), ("EDGE", "ELEV"), ("EDGE", "GND")]:
    base = P[pn] & L[ln]
    S = {"LAND": C["LAND"], "FG": C["FG"], "G2": C["G2"], "DOWNmid": C["DOWNmid"], "UP1": C["UP1-4"] & (uk == 1),
         "UP2": C["UP1-4"] & (uk == 2), "UP3": C["UP1-4"] & (uk == 3), "UP4": C["UP1-4"] & (uk == 4),
         "UP5+": C["UP5+"], "G3+": C["G3+"]}
    S = {k: np.flatnonzero(v & base) for k, v in S.items()}
    out(f"\n==== channel {ch}, {pn}-{ln}: " + " ".join(f"{k}:{len(v)}" for k, v in S.items()))
    if len(S["LAND"]) < 5:
        continue
    out("  mean maps (7x7)")
    keys = list(S.keys())
    out("   " + "".join(f"{k:>23s}" for k in keys))
    M = {k: F[v].mean(0).reshape(7, 7) if len(v) else np.zeros((7, 7)) for k, v in S.items()}
    for r in range(7):
        out("   " + "".join("  " + " ".join(f"{M[k][r, c]:2.0f}" if False else f"{M[k][r, c]:.1f}"[:3] for c in range(7)) for k in keys))
    nf = np.r_[S["UP1"], S["UP2"], S["UP3"], S["UP4"]]
    a1 = auc_matrix(F[S["LAND"]], F[nf]).reshape(7, 7)
    a2 = auc_matrix(F[S["LAND"]], F[S["G3+"]]).reshape(7, 7) if len(S["G3+"]) else np.full((7, 7), np.nan)
    a3 = auc_matrix(F[S["LAND"]], F[S["UP5+"]]).reshape(7, 7) if len(S["UP5+"]) else np.full((7, 7), np.nan)
    a4 = auc_matrix(F[S["FG"]], F[nf]).reshape(7, 7)
    a5 = auc_matrix(F[S["FG"]], F[S["G3+"]]).reshape(7, 7) if len(S["G3+"]) else np.full((7, 7), np.nan)
    out("  AUC maps: LAND>UP1-4 | LAND>G3+ | LAND>UP5+ | FG>UP1-4 | FG>G3+")
    for r in range(7):
        out("   " + " | ".join(" ".join(f"{A[r, c]:.2f}" for c in range(7)) for A in (a1, a2, a3, a4, a5)))
(HERE / f"s7_channel{ch}.txt").write_text("\n".join(lines), encoding="utf-8")
