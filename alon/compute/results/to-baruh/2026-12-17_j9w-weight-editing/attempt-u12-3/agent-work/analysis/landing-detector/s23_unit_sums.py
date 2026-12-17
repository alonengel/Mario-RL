"""Three hand sums of existing active units (fixed in advance, no search) as landing detectors, SC-GND, per regime,
calls 000 (exact hidden) and 001 (recorded hidden). Rank AUCs LAND / FG vs UP1-4, UP5+, G3+. Statistics only.
  H1 = u349+u367+u322+u432+u137 (round-1 'stuck' units said to switch on at the LAND row near tall pipes)
  H2 = u379+u463+u335           (the three best FG-side units in s9, HIGH regime)
  H3 = u89+u181+u153+u70        (round-1 DOWN-side air units)"""
import numpy as np
from ld_common import load, categories, positions, levels, auc1, HERE

SUMS = {"H1": [349, 367, 322, 432, 137], "H2": [379, 463, 335], "H3": [89, 181, 153, 70]}
lines = []


def out(s=""):
    lines.append(s)
    print(s)


for call in (0, 1):
    d = load(hidden=True, call=call, features=False)
    C = categories(d)
    P = positions(d)
    L = levels(d)
    base = P["SC"] & L["GND"]
    out(f"\n### call {call:03d} SC-GND")
    for name, us in SUMS.items():
        v = d["H"][:, us].sum(1)
        for rg, rn in ((2, "HIGH"), (1, "MID"), (0, "LOW")):
            b = base & (d["reg"] == rg)
            if (C["LAND"] & b).sum() < 5 or (C["UP1-4"] & b).sum() < 5:
                continue
            res = []
            for tn in ("LAND", "FG"):
                T = v[C[tn] & b]
                res.append(f"{tn}: " + " ".join(
                    f">{nn} {auc1(T, v[C[nn] & b]):.2f}" for nn in ("UP1-4", "UP5+", "G3+") if (C[nn] & b).sum() >= 5))
            out(f"  {name} {rn:4s} (n LAND {int((C['LAND'] & b).sum())}): " + " | ".join(res))
(HERE / "s23_unit_sums.txt").write_text("\n".join(lines), encoding="utf-8")
