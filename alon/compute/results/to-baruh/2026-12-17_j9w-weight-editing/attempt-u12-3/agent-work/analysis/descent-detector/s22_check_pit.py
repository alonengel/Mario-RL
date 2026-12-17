"""Check: near-scroll DOWN rows with feet >= 72 (feet row values and x positions)."""
import numpy as np

from auclib import load0

d, t = load0()
s = (d["m"] >= 100) & (d["m"] <= 125) & (d["phase"] == 2) & (d["y"] >= 72)
print("n", s.sum(), "feet", d["y"][s].tolist(), "x", d["x"][s].tolist(), "ep", d["ep"][s].tolist())
