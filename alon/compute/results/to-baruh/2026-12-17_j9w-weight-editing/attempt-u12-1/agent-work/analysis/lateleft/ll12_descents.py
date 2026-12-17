"""Compare the air rows of the descent after pipe 3 (x 760-830) with those after pipe 4 (x 925-1000) and after
pipe 2 (x 640-700), calls 0-3: per live unit the min/median/max pre-activation in each set; units that separate
pipe-4 descent from pipe-3 descent are listed first (by the gap min(p4) - max(p3)).
Usage: python work/analysis/lateleft/ll12_descents.py"""
import numpy as np
from lllib import load

sets = {"p2desc": (640, 700), "p3desc": (760, 830), "p4desc": (925, 1000)}
P = {k: [] for k in sets}
for call in (0, 1, 2, 3):
    d = load(call)
    rows = d["rows"]
    x = d["tr"]["x_before"][rows]
    air = d["z"]["airborne"][rows].astype(bool)
    feet = d["z"]["mario_row_bottom"][rows]
    for k, (lo, hi) in sets.items():
        m = (x >= lo) & (x < hi) & air & (feet < 66)
        P[k].append(d["pre"][m])
P = {k: np.concatenate(v) for k, v in P.items()}
print({k: len(v) for k, v in P.items()})
allp = np.concatenate(list(P.values()))
live = np.flatnonzero((allp > 0).mean(0) > 0.01)
rows = []
for u in live:
    s = {k: (P[k][:, u].min(), np.median(P[k][:, u]), P[k][:, u].max()) for k in P}
    sep = np.quantile(P["p4desc"][:, u], 0.25) - np.quantile(P["p3desc"][:, u], 0.75)
    rows.append((sep, u, s))
rows.sort(key=lambda t: -t[0])
print(f"{'unit':>4s} {'sep':>6s} | " + " | ".join(f"{k:>18s}" for k in sets))
for sep, u, s in rows[:15] + [("--", None, None)] + rows[-8:]:
    if u is None:
        print("  ...")
        continue
    print(f"{u:4d} {sep:6.1f} | " + " | ".join(f"{s[k][0]:5.1f} {s[k][1]:5.1f} {s[k][2]:5.1f}" for k in sets))
print("sep = q25(p4desc) - q75(p3desc); each set: min median max")
