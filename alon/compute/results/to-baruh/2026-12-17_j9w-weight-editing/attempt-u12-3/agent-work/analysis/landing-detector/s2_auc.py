"""Per-feature rank AUCs (statistics only): TARGET (LAND or FG) vs must-not-fire sets (UP1-4, UP5+, G3+), conditioned
on screen position and support level. Writes s2_auc.txt and s2_auc.npz (AUC arrays per condition)."""
import numpy as np
from ld_common import load, categories, positions, levels, auc_matrix, fname, HERE

d = load(hidden=False)
C = categories(d)
P = positions(d)
L = levels(d)
F = d["F"]
lines = []


def out(s=""):
    lines.append(s)
    print(s)


conds = [("SC", "GND"), ("SC", "ELEV"), ("LEFT", "GND"), ("EDGE", "ELEV"), ("EDGE", "GND")]
store = {}
for pn, ln in conds:
    pm, lm = P[pn], L[ln]
    sets = {k: np.flatnonzero(C[k] & pm & lm) for k in ["LAND", "FG", "UP1-4", "UP5+", "G3+", "G2", "DOWNmid"]}
    T = np.r_[sets["LAND"], sets["FG"]]
    out(f"\n===== {pn}-{ln}: LAND {len(sets['LAND'])} FG {len(sets['FG'])} | UP1-4 {len(sets['UP1-4'])} "
        f"UP5+ {len(sets['UP5+'])} G3+ {len(sets['G3+'])} | G2 {len(sets['G2'])} DOWNmid {len(sets['DOWNmid'])}")
    if len(T) < 10:
        continue
    res = {}
    for tn, tidx in (("T", T), ("LAND", sets["LAND"]), ("FG", sets["FG"])):
        for nn in ["UP1-4", "UP5+", "G3+"]:
            if len(sets[nn]) < 5:
                continue
            res[(tn, nn)] = auc_matrix(F[tidx], F[sets[nn]])
    for k, v in res.items():
        store[f"{pn}_{ln}_{k[0]}_{k[1]}"] = v
    for tn in ["T", "LAND", "FG"]:
        keys = [k for k in res if k[0] == tn]
        if not keys:
            continue
        A = np.stack([res[k] for k in keys])
        hi = A.min(0)   # target above all must-not-fire sets
        lo = A.max(0)   # target below all must-not-fire sets (inverted feature)
        out(f" -- {tn} vs {[k[1] for k in keys]}: best min-AUC (target higher) {hi.max():.3f}; "
            f"best (target lower) {1 - lo.min():.3f}; #features min-AUC>=0.8: {(hi >= 0.8).sum()}, >=0.9: {(hi >= 0.9).sum()}")
        o = np.argsort(-hi)[:15]
        out("    target-HIGHER features: feat  " + " ".join(f"AUCvs{k[1]}" for k in keys) +
            "   mean T | " + " ".join(k[1] for k in keys))
        tid = {"T": T, "LAND": sets["LAND"], "FG": sets["FG"]}[tn]
        for j in o:
            means = [F[sets[k[1]], j].astype(np.float32).mean() for k in keys]
            out(f"     {j:4d} {fname(j):11s} " + " ".join(f"{res[k][j]:.3f}" for k in keys) +
                f"   {F[tid, j].astype(np.float32).mean():.3f} | " + " ".join(f"{v:.3f}" for v in means))
        o = np.argsort(lo)[:8]
        out("    target-LOWER features:")
        for j in o:
            means = [F[sets[k[1]], j].astype(np.float32).mean() for k in keys]
            out(f"     {j:4d} {fname(j):11s} " + " ".join(f"{res[k][j]:.3f}" for k in keys) +
                f"   {F[tid, j].astype(np.float32).mean():.3f} | " + " ".join(f"{v:.3f}" for v in means))
    # channel summary for T: best cell per channel
    keys = [k for k in res if k[0] == "T"]
    A = np.stack([res[k] for k in keys]).min(0).reshape(64, 49)
    best = A.max(1)
    oc = np.argsort(-best)[:12]
    out("    channels by best min-AUC cell (T higher): " + " ".join(
        f"c{c}:{best[c]:.2f}@({A[c].argmax() // 7},{A[c].argmax() % 7})" for c in oc))
np.savez(HERE / "s2_auc.npz", **store)
(HERE / "s2_auc.txt").write_text("\n".join(lines), encoding="utf-8")
