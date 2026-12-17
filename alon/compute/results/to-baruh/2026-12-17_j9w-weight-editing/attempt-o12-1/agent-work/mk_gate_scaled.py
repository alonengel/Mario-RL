"""Gated 'blocked -> go right' unit, scaled by alpha to keep the edit small:
unit 0 (never active in base) := ReLU(alpha * (sum of pre-activations of units 322,349,432,379,367 - T));
W9[:, 0] := 0 except right-move bonuses (given per unit of the unscaled gate, divided by alpha)."""
import numpy as np, sys

U = [322, 349, 432, 379, 367]
out, T, alpha = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
coefs = dict()
for item in sys.argv[4].split(","):
    k, v = item.split(":")
    coefs[int(k)] = float(v)
w = dict(np.load("base.npz"))
w["7.weight"][0] = (np.float32(alpha) * w["7.weight"][U].sum(0)).astype(np.float32)
w["7.bias"][0] = np.float32(alpha * (float(w["7.bias"][U].sum()) - T))
w["9.weight"][:, 0] = 0
for a, c in coefs.items():
    w["9.weight"][a, 0] = np.float32(c / alpha)
for k in w:
    assert w[k].dtype == np.float32
np.savez(out, **w)
print("saved", out)
