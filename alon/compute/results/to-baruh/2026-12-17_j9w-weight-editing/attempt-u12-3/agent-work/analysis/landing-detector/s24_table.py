"""Report table: firing fraction (h>0) of the LD unit per category, regime and call (SC-GND rows, and all rows)."""
import numpy as np
from ld_common import load, categories, positions, levels, HERE

U = np.load(HERE / "ld_unit.npz")
w7 = U["w7_row"].astype(np.float64)
b7 = float(U["b7"])
nz = np.flatnonzero(w7)
cats = ["LAND", "FG", "G2", "DOWNmid", "UP1-4", "UP5+", "G3+"]
lines = []
for call in (0, 1):
    d = load(hidden=False, call=call)
    C = categories(d)
    P = positions(d)
    L = levels(d)
    h = np.maximum(0, d["F"][:, nz].astype(np.float64) @ w7[nz] + b7)
    for scope, sm in (("SC-GND", P["SC"] & L["GND"]), ("all rows", np.ones(len(h), bool))):
        for rg, rn in ((2, "HIGH"), (1, "MID"), (0, "LOW")):
            m = sm & (d["reg"] == rg)
            row = " | ".join(f"{k} {(h[C[k] & m] > 0).mean():.2f} ({int((C[k] & m).sum())})" if (C[k] & m).sum() else f"{k} -"
                             for k in cats)
            lines.append(f"call {call:03d} {scope:8s} {rn:4s}: {row}")
    uk = d["uk"]
    m = P["SC"] & L["GND"]
    lines.append(f"call {call:03d} SC-GND by ascent index k (fire fraction): " + " ".join(
        f"k{k} {(h[(uk == k) & m] > 0).mean():.2f}" for k in range(1, 9) if ((uk == k) & m).sum()))
print("\n".join(lines))
(HERE / "s24_table.txt").write_text("\n".join(lines), encoding="utf-8")
