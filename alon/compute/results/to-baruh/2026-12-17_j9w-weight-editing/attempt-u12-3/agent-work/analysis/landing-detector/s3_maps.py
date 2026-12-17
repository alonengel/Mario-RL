"""Channel x cell mean maps per category in the scroll-column / ground-level condition (SC-GND), plus a per-cell
contrast (target mean minus the larger must-not-fire mean, in units of the pooled must-not-fire SD). Statistics only."""
import numpy as np
from ld_common import load, categories, positions, levels, auc_matrix, fname, HERE

d = load(hidden=False)
C = categories(d)
P = positions(d)
L = levels(d)
F = d["F"]
uk = d["uk"]
lines = []


def out(s=""):
    lines.append(s)
    print(s)


for ln in ["GND", "ELEV"]:
    base = P["SC"] & L[ln]
    cats = {
        "G3+": C["G3+"], "G2": C["G2"], "UP1": C["UP1-4"] & (uk == 1), "UP2": C["UP1-4"] & (uk == 2),
        "UP3": C["UP1-4"] & (uk == 3), "UP4": C["UP1-4"] & (uk == 4), "UP5+": C["UP5+"], "DOWNmid": C["DOWNmid"],
        "LAND": C["LAND"], "FG": C["FG"],
    }
    S = {k: np.flatnonzero(v & base) for k, v in cats.items()}
    out(f"\n######## SC-{ln}: " + " ".join(f"{k}:{len(v)}" for k, v in S.items()))
    M = {k: F[v].astype(np.float32).mean(0).reshape(64, 7, 7) for k, v in S.items() if len(v)}
    SD = {k: F[v].astype(np.float32).std(0).reshape(64, 7, 7) for k, v in S.items() if len(v)}
    # contrast for LAND and FG vs the max of must-not-fire means
    for tn in ["LAND", "FG"]:
        nf = ["G3+", "UP1", "UP2", "UP3", "UP4", "UP5+"]
        mx = np.max(np.stack([M[k] for k in nf if k in M]), 0)
        sd = np.sqrt(np.mean(np.stack([SD[k] ** 2 for k in nf if k in SD]), 0)) + 0.05
        con = (M[tn] - mx) / sd
        o = np.argsort(-con.ravel())[:12]
        out(f" {tn}: top cells by (mean_T - max_mustnot_mean)/sd: " + " ".join(
            f"c{j // 49}({(j % 49) // 7},{j % 7}):{con.ravel()[j]:.2f}" for j in o))
    # print maps of a few channels
    chans = [24, 51, 25, 26, 46, 53, 8, 54, 48, 4, 2, 15, 63, 6, 38, 56]
    for c in chans:
        out(f"\n  channel {c}: mean maps (rows 0-6 of the 7x7 grid; cols 0-6)")
        keys = [k for k in ["G3+", "UP1", "UP2", "UP3", "UP4", "LAND", "FG", "G2", "DOWNmid"] if k in M]
        out("   " + "".join(f"{k:>30s}" for k in keys))
        for r in range(7):
            out("   " + "".join("  " + " ".join(f"{M[k][c, r, cc]:3.1f}" for cc in range(7)) for k in keys))
(HERE / "s3_maps.txt").write_text("\n".join(lines), encoding="utf-8")
