"""Alternative: a thresholded 'stuck detector' unit built from a dead hidden unit.
W7[u] = sum of W7 rows of 322,349,367,379; b7[u] = sum of their biases - theta; W9[:,u] = 0 except W9[R+A,u] = c."""
import numpy as np
from common import NAMES
from evaltool import evaluate, list_changes, data

d = data()
w = d["w"]
Hb = d["Hb"]
U = [322, 349, 367, 379]
dead = np.flatnonzero((Hb > 0).sum(0) == 0)
# choose a dead unit whose pre-activation is the most negative on recorded states (clearly unused)
pre_all = d["F"] @ w["7.weight"][dead].T + w["7.bias"][dead]
u = int(dead[np.argmin(pre_all.max(0))])
print("dead units:", len(dead), " using unit", u, " its max pre-activation on recorded states:", pre_all.max(0).min())
theta, c = 20.0, 0.1
wn = {k: v.copy() for k, v in w.items()}
wn["7.weight"][u] = w["7.weight"][U].sum(0)
wn["7.bias"][u] = np.float32(w["7.bias"][U].sum() - theta)
wn["9.weight"][:, u] = 0
wn["9.weight"][2, u] = np.float32(c)
out = evaluate(wn, f"detector unit {u}: relu(P - {theta}) -> R+A * {c}")
list_changes(out, (1, 2), maxn=100)
np.savez(str(d.get("out", "")) or "<packet>/work/agents/stuck-units/detector_theta20_c0.1.npz", **wn)
