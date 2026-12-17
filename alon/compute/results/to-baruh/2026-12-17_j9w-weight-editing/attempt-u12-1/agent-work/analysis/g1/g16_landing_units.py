"""Statistics only. Landings in the first-Goomba zone (first on-ground row after >= 2 airborne rows, x 240-300, call 0;
identical in call 1): which units peak at the landing decision (k0) compared with the next on-ground decision (k+1)?
A 'release once, then press' edit needs a signal that is high at k0 and low at k+1. Also prints, for the best units,
their maximum over the rows that must not be pushed towards releasing A (greedy holds A, not a G1 landing k0).
Usage: python work/analysis/g1/g16_landing_units.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, HA  # noqa: E402

d = load_call_data(0)
g = d["on_ground"].astype(bool)
ep, x = d["episode"], d["x_before"]
k0, k1 = [], []
info = []
for i in range(2, len(g) - 1):
    if g[i] and not g[i - 1] and not g[i - 2] and ep[i - 2] == ep[i] and 240 <= x[i] <= 300 and d["Q1"][i].max() > 5:
        j = i + 1
        if j < len(g) and ep[j] == ep[i] and g[j]:
            k0.append(i); k1.append(j)
            info.append((ep[i], d["step"][i], x[i], d["a_held_prev"][i]))
k0, k1 = np.array(k0), np.array(k1)
print("G1 landings with a following ground decision (ep, step, x, A held at landing):", info)
P = d["pre"]
diff = P[k0] - P[k1]
frac = (diff > 0).mean(0)
mind = diff.min(0)
gA = HA[d["g1"]]
keep = gA.copy(); keep[k0] = False
order = np.argsort(-mind)
print(" unit | min(k0-k1) | mean(k0-k1) | frac k0>k1 | mean k0 | mean k1 | max over other greedy-A rows (call 0)")
for u in order[:12]:
    print(f" {u:4d} | {mind[u]:+7.2f} | {diff[:, u].mean():+7.2f} | {frac[u]:.2f} | {P[k0, u].mean():7.2f} | {P[k1, u].mean():7.2f} | {P[keep, u].max():7.2f}")
