"""Information check (diagnostic, not a weight search): can a SMALL equal-weight set of conv features separate the
landing rows from the must-not-fire rows out of sample?  Fixed a-priori recipe, run once per target definition:
  on episode half A, rank features by min rank-AUC (target vs UP1-4, UP5+, G3+) in SC-GND; take the top 5
  'target-higher' and the top 5 'target-lower' features (at most one per channel); weight +1/SD or -1/SD
  (SD over SC rows of half A); evaluate the sum on half B (AUCs and firing at the half-A p95 threshold), and swap.
Statistics only: no regression, no gradient, one fixed recipe."""
import numpy as np
from ld_common import load, categories, positions, levels, auc_matrix, auc1, fname, HERE

d = load(hidden=False)
C = categories(d)
P = positions(d)
L = levels(d)
F = d["F"]
ep = d["ep"]
base = P["SC"] & L["GND"]
halfA = (ep % 2) == 0
lines = []


def out(s=""):
    lines.append(s)
    print(s)


def pick(tmask, hmask, k=5):
    T = np.flatnonzero(tmask & base & hmask)
    A = np.stack([auc_matrix(F[T], F[np.flatnonzero(C[nn] & base & hmask)]) for nn in ["UP1-4", "UP5+", "G3+"]])
    mn, mx = A.min(0), A.max(0)
    pos, neg, used = [], [], set()
    for j in np.argsort(-mn):
        if j // 49 not in used:
            pos.append(j)
            used.add(j // 49)
        if len(pos) == k:
            break
    for j in np.argsort(mx):
        if j // 49 not in used:
            neg.append(j)
            used.add(j // 49)
        if len(neg) == k:
            break
    return pos, neg, mn, mx


for tname in ["LAND", "TARGET"]:
    out(f"\n######## target = {tname}")
    for hn, hA, hB in (("A->B", halfA, ~halfA), ("B->A", ~halfA, halfA)):
        pos, neg, mn, mx = pick(C[tname], hA)
        sd = F[np.flatnonzero(P["SC"] & hA)].astype(np.float32).std(0) + 1e-3
        w = np.zeros(3136)
        w[pos] = 1 / sd[pos]
        w[neg] = -1 / sd[neg]
        out(f" {hn}: picked + " + " ".join(f"{fname(j)}({mn[j]:.2f})" for j in pos) + " | - " +
            " ".join(f"{fname(j)}({1 - mx[j]:.2f})" for j in neg))
        for hh, lab in ((hA, "in-sample"), (hB, "held-out ")):
            s = F.astype(np.float32) @ w if False else (F[:, np.r_[pos, neg]].astype(np.float64) @ w[np.r_[pos, neg]])
            T = s[C[tname] & base & hh]
            res = []
            for nn in ["UP1-4", "UP5+", "G3+"]:
                res.append(f"{nn} {auc1(T, s[C[nn] & base & hh]):.2f}")
            nf = s[(C["UP1-4"] | C["G3+"]) & base & hA]
            th = np.percentile(nf, 95)
            fr = {k: (s[C[k] & base & hh] > th).mean() for k in ["LAND", "FG", "UP1-4", "UP5+", "G3+", "DOWNmid", "G2"]}
            out(f"    {lab} AUC {tname}>: " + ", ".join(res) + " | fire@p95(halfA NF): " +
                " ".join(f"{k}:{v:.2f}" for k, v in fr.items()))
        # single best feature for comparison
        j = pos[0]
        for hh, lab in ((hA, "in-sample"), (hB, "held-out ")):
            x = F[:, j].astype(np.float64)
            T = x[C[tname] & base & hh]
            out(f"    single {fname(j)} {lab}: " + ", ".join(
                f"{nn} {auc1(T, x[C[nn] & base & hh]):.2f}" for nn in ["UP1-4", "UP5+", "G3+"]))
(HERE / "s10_split_check.txt").write_text("\n".join(lines), encoding="utf-8")
