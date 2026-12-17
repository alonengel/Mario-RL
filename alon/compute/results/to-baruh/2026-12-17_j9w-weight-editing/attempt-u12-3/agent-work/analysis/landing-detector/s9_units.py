"""The 67 active hidden units (exact float32 activations) as landing detectors: rank AUCs of LAND / FG / LAND+FG vs
UP1-4, UP5+, G3+ per position/level condition and regime, firing fractions (h > 0), and a few hand sums.
Statistics only (no fitting)."""
import numpy as np
from ld_common import load, categories, positions, levels, auc_matrix, ROOT, HERE

d = load(features=False)
C = categories(d)
P = positions(d)
L = levels(d)
H = d["H"]
alive = np.load(ROOT / "work/alive_units.npy")
Ha = H[:, alive]
reg = d["reg"]
lines = []


def out(s=""):
    lines.append(s)
    print(s)


conds = [("SC", "GND", None), ("SC", "GND", 2), ("SC", "GND", 1), ("SC", "GND", 0), ("SC", "ELEV", None),
         ("LEFT", "GND", None), ("EDGE", "ELEV", None)]
for pn, ln, rg in conds:
    base = P[pn] & L[ln]
    if rg is not None:
        base = base & (reg == rg)
    S = {k: np.flatnonzero(C[k] & base) for k in ["LAND", "FG", "UP1-4", "UP5+", "G3+"]}
    tag = f"{pn}-{ln}" + ("" if rg is None else f" reg={'LMH'[rg]}")
    out(f"\n=== {tag}: " + " ".join(f"{k}:{len(v)}" for k, v in S.items()))
    if len(S["LAND"]) < 5 or len(S["UP1-4"]) < 5:
        continue
    for tn, T in (("LAND", S["LAND"]), ("FG", S["FG"]), ("T", np.r_[S["LAND"], S["FG"]])):
        A = []
        for nn in ["UP1-4", "UP5+", "G3+"]:
            if len(S[nn]) >= 5:
                A.append(auc_matrix(Ha[T], Ha[S[nn]]))
        A = np.stack(A)
        mn = A.min(0)
        mx = A.max(0)
        o = np.argsort(-mn)[:6]
        ol = np.argsort(mx)[:4]
        out(f"  {tn:4s} higher (min AUC over UP1-4/UP5+/G3+): " + " ".join(
            f"u{alive[j]}:{mn[j]:.2f}[fire T {(Ha[T, j] > 0).mean():.2f} U {(Ha[S['UP1-4'], j] > 0).mean():.2f} "
            f"G {(Ha[S['G3+'], j] > 0).mean() if len(S['G3+']) else float('nan'):.2f}]" for j in o))
        out(f"  {tn:4s} lower: " + " ".join(f"u{alive[j]}:{1 - mx[j]:.2f}" for j in ol))
# hand sums of the 'stuck' units mentioned in round 1
stuck = [349, 367, 322, 432, 137]
s = H[:, stuck].sum(1)
out("\nHand sum 349+367+322+432+137 (round 1 'stuck' units), mean / firing fraction per category:")
for pn, ln in [("SC", "GND"), ("SC", "ELEV")]:
    base = P[pn] & L[ln]
    for rg in (2, 1, 0):
        bb = base & (reg == rg)
        out(f"  {pn}-{ln} reg {'LMH'[rg]}: " + " ".join(
            f"{k}:{s[C[k] & bb].mean() if (C[k] & bb).sum() else float('nan'):.1f}/{(s[C[k] & bb] > 0).mean() if (C[k] & bb).sum() else float('nan'):.2f}(n{int((C[k] & bb).sum())})"
            for k in ["LAND", "FG", "G2", "UP1-4", "UP5+", "G3+", "DOWNmid"]))
(HERE / "s9_units.txt").write_text("\n".join(lines), encoding="utf-8")
