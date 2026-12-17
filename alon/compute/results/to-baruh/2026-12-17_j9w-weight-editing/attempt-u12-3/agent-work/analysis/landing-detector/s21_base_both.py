"""Tall-pipe base zone (ground level, x in [P-30, P+2] for P = 594, 722, 898, scroll column) in BOTH calls:
per-feature rank AUCs of LAND and FG vs UP1-4 and vs G3+; features ranked by the minimum over the four AUCs
(call 000 and call 001 separately), to see whether a place-specific 'landing at a pipe base' signal is stable.
Statistics only."""
import numpy as np
from ld_common import load, categories, positions, levels, auc_matrix, fname, HERE

lines = []


def out(s=""):
    lines.append(s)
    print(s)


res = {}
for call in (0, 1):
    d = load(hidden=False, call=call)
    C = categories(d)
    P = positions(d)
    L = levels(d)
    x = d["x"]
    zone = np.zeros(len(x), bool)
    for p in (594, 722, 898):
        zone |= (x >= p - 30) & (x <= p + 2)
    z = zone & L["GND"] & P["SC"]
    S = {k: np.flatnonzero(C[k] & z) for k in ["LAND", "FG", "UP1-4", "G3+", "DOWNmid", "G2"]}
    out(f"call {call:03d} base zone (SC, ground): " + " ".join(f"{k}:{len(v)}" for k, v in S.items()))
    F = d["F"]
    for tn in ["LAND", "FG"]:
        a1 = auc_matrix(F[S[tn]], F[S["UP1-4"]])
        a2 = auc_matrix(F[S[tn]], F[S["G3+"]])
        res[(call, tn)] = (a1, a2)
for tn in ["LAND", "FG"]:
    A = np.stack([res[(0, tn)][0], res[(0, tn)][1], res[(1, tn)][0], res[(1, tn)][1]])
    mn = A.min(0)
    o = np.argsort(-mn)[:12]
    out(f"\n{tn} higher (min over call000 vs UP1-4, vs G3+, call001 vs UP1-4, vs G3+): " +
        " ".join(f"{fname(j)}:{A[0, j]:.2f}/{A[1, j]:.2f}/{A[2, j]:.2f}/{A[3, j]:.2f}" for j in o))
    mx = A.max(0)
    o = np.argsort(mx)[:8]
    out(f"{tn} lower: " + " ".join(f"{fname(j)}:{A[0, j]:.2f}/{A[1, j]:.2f}/{A[2, j]:.2f}/{A[3, j]:.2f}" for j in o))
(HERE / "s21_base_both.txt").write_text("\n".join(lines), encoding="utf-8")
