"""LD unit firing on landings in the first-Goomba area (x < 400) and at the pipe bases, both calls (check for the
report). Statistics only."""
import numpy as np
from ld_common import load, categories, positions, levels, HERE

U = np.load(HERE / "ld_unit.npz")
w7 = U["w7_row"].astype(np.float64)
b7 = float(U["b7"])
nz = np.flatnonzero(w7)
for call in (0, 1):
    d = load(hidden=False, call=call)
    C = categories(d)
    P = positions(d)
    L = levels(d)
    h = np.maximum(0, d["F"][:, nz].astype(np.float64) @ w7[nz] + b7)
    x = d["x"]
    zone_fg = (x < 400) & P["SC"] & L["GND"]
    base = np.zeros(len(x), bool)
    for p in (594, 722, 898):
        base |= (x >= p - 30) & (x <= p + 2)
    base &= L["GND"]
    for nm, z in (("x<400 SC-GND", zone_fg), ("pipe-base zone (ground)", base)):
        print(f"call {call:03d} {nm}: " + " ".join(
            f"{k}:{int((h[C[k] & z] > 0).sum())}/{int((C[k] & z).sum())}" for k in ["LAND", "FG", "UP1-4", "G3+"]))
