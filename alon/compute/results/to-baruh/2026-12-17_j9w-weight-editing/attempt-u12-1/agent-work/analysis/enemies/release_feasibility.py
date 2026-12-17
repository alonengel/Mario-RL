"""Could ONE hidden unit carry a selective 'release A while descending' edit?
Edit family: lower all five A actions by d * h_u (9.weight column u). A decision with A-preference aPref > 0 flips to
its best non-A action iff d * h_u > aPref, i.e. iff r_u = h_u / aPref > 1/d.
Sets (non-stuck rows, greedy holds A):
  FLIP  = harmful presses: descending, and Mario lands within the next 3 decisions with A still held at landing
  KEEP1 = ascending (A extends the jump)
  KEEP2 = jump starts (A newly pressed on the ground / at landing)
For each unit: the d that flips half / all of FLIP and the fraction of KEEP1/KEEP2 flipped at that d.
This is a feasibility statistic: it reports the best trade-offs found, it does not choose an edit.
Usage: python work/analysis/enemies/release_feasibility.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
H = tr["hidden"].astype(np.float32)
ep = tr["episode"]
n = len(ep)
ns = z["qmax"] >= 5
gA = z["greedy_holds_A"]
ap = z["a_pref"]
og = z["on_ground"]
air = z["airborne"]
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
act = tr["action"]
flip = np.zeros(n, bool)
for i in np.flatnonzero(ns & gA & z["descending"]):
    # look ahead: first on-ground row within 3 decisions, same episode; A held at that landing?
    for k in range(1, 4):
        j = i + k
        if j >= n or ep[j] != ep[i]:
            break
        if og[j]:
            if z["a_held_prev"][j] == 1 and all(HA[act[t]] for t in range(i, j)):
                flip[i] = True
            break
keep1 = ns & gA & z["ascending"]
keep2 = ns & gA & (og | z["landing"]) & (z["a_held_prev"] == 0)
print("FLIP", flip.sum(), "KEEP1 (ascending)", keep1.sum(), "KEEP2 (jump starts)", keep2.sum())
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
for nm, m in (("FLIP", flip), ("KEEP1", keep1), ("KEEP2", keep2)):
    g = z["greedy"][m]
    print(f"  greedy actions in {nm}:", {NAMES[a]: int((g == a).sum()) for a in np.unique(g)},
          f"| aPref median {np.median(ap[m]):.2f} | x regions:", np.histogram(tr['x_before'][m], bins=[0, 236, 320, 540, 700, 900, 3200])[0])
res_ = []
for u in range(512):
    rf = H[flip, u] / np.maximum(ap[flip], 1e-3)
    if (H[flip, u] > 0).mean() < 0.5:
        continue
    r1 = H[keep1, u] / np.maximum(ap[keep1], 1e-3)
    r2 = H[keep2, u] / np.maximum(ap[keep2], 1e-3)
    out = [u]
    for qf in (0.5, 0.8):
        thr = np.quantile(rf, 1 - qf)          # flipping fraction qf of FLIP needs 1/d <= thr
        out += [1 / thr if thr > 0 else np.inf, (r1 > thr).mean(), (r2 > thr).mean()]
    res_.append(out)
res_ = np.array(res_)
order = np.argsort(res_[:, 2] + res_[:, 3])
print("unit | d to flip 50% of FLIP: KEEP1 flipped, KEEP2 flipped | d to flip 80%: KEEP1, KEEP2")
for r in res_[order][:10]:
    print(f" {int(r[0]):3d} | d {r[1]:.3f}: {r[2]:.2f} {r[3]:.2f} | d {r[4]:.3f}: {r[5]:.2f} {r[6]:.2f}")
