"""Top conv-feature weights of a hidden unit's 7.weight row, and their typical feature values in groups.
python rowinfo.py UNIT [K]"""
import sys

import numpy as np

from common import ME, NETS, load_call, load_net

u = int(sys.argv[1])
K = int(sys.argv[2]) if len(sys.argv) > 2 else 15
w = load_net(NETS[2])
row = w["7.weight"][u]
print(f"unit {u}: bias {w['7.bias'][u]:+.3f}, |row| {np.linalg.norm(row):.3f}")
# feature statistics in the gap (call 2): mean value of each feature in landing vs falling vs rising decisions
d = load_call(2)
cl = np.load(ME / "classes002.npz")
x = d["x_before"]
F = d["feat"]
grp = {
    "FALL": (cl["cls"] == "FALL") & (x >= 660) & (x <= 700),
    "RISE1": (cl["cls"] == "RISE1") & (x >= 660) & (x <= 700),
    "LANDF": (cl["cls"] == "LANDF") & (x >= 660) & (x <= 700),
    "LANDH": (cl["cls"] == "LANDH") & (x >= 660) & (x <= 710),
}
order = np.argsort(-np.abs(row))[:K]
print("feat  ch r c   weight | mean value: " + " ".join(f"{g:>6s}" for g in grp) + " | contrib RISE1-FALL")
for f in order:
    ch, r, c = f // 49, (f % 49) // 7, f % 7
    vals = [F[m, f].mean() for m in grp.values()]
    print(f"{f:4d} {ch:3d} {r} {c} {row[f]:+.3f} | " + " ".join(f"{v:6.2f}" for v in vals)
          + f" | {row[f] * (vals[1] - vals[0]):+.2f}")
tot = {g: (F[m] @ row + w["7.bias"][u]).mean() for g, m in grp.items()}
print("mean pre-activation:", {g: round(float(v), 2) for g, v in tot.items()})
