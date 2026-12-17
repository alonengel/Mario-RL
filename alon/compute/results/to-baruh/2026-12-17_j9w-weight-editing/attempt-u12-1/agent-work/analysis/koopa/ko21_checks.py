"""Small fact checks for the report: size of the protected set (TOFF union K13), and the largest pre122 outside the first
Goomba (x 200-330) per call.
Usage: python work/analysis/koopa/ko21_checks.py
"""
import numpy as np
from kolib import HERE, zone_of

S = dict(np.load(HERE / "sets.npz"))
P = S["TOFF"].astype(bool) | S["K13"].astype(bool)
print("protected rows (TOFF | K13):", int(P.sum()), "; overlap TOFF & K13:", int((S["TOFF"] & S["K13"]).sum()))
p122 = S["pre"][:, 122].astype(np.float64)
for c in range(6):
    m = (S["call"] == c) & ~((S["x"] >= 200) & (S["x"] < 330))
    k = np.flatnonzero(m)[np.argmax(p122[m])]
    print(f"call {c}: max pre122 outside x 200-330 = {p122[k]:+.2f} at e{S['ep'][k]} s{S['step'][k]} x {S['x'][k]} "
          f"({zone_of(S['x'][k])})")
