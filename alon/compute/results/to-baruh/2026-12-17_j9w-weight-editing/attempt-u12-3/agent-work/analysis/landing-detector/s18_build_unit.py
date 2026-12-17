"""Hand-assemble the landing unit LD (no fitting; every number below is a stated rule applied once):
  features : f1 = conv feature c24(4,2) (index 1206), f2 = c63(4,2) (index 3117) -- the same grid cell, which covers
             picture rows 32-67 x cols 16-51, i.e. the air just above the ground line at Mario's scroll column.
             c24(4,2) has a sharp peak on the last airborne decision before a ground touchdown; c63(4,2) dips there.
  weights  : +1 / SD(f1) and -1 / SD(f2), SD over the call-000 scroll-column rows (the features' typical size).
  bias     : -theta, theta = 90th percentile of the weighted sum over the call-000 SC-GND must-not-fire rows
             (UP1-4 and G3+), so the unit is silent on 90% of them by construction.
  unit     : a hidden unit that never fires in call 000 nor call 001; its whole 7.weight row is replaced
             (old entries set to 0) and its 7.bias set to -theta.
  W9 col   : release column, c on the twin and -c on the A-action for (2->1, 4->3, 5->0, 7->6, 9->8); 0 elsewhere.
             c = 1 / median(h) over the firing call-000 SC-GND LAND rows, i.e. a typical firing LAND row loses
             about 2 Q-units of A-advantage (HIGH-regime LAND A-advantage median 1.59, DOWN 2.00).
Saves ld_unit.npz / ld_w7_row.npy / ld_b7.npy / ld_w9_col.npy and cand_ld_on_try1.npz (= work/try1.npz + unit)."""
import json
import numpy as np
from ld_common import load, categories, positions, levels, load_weights, ROOT, HERE, PAIRS

d0 = load(hidden=True, call=0)
d1 = load(hidden=True, call=1)
C0 = categories(d0)
P0 = positions(d0)
L0 = levels(d0)
F0 = d0["F"]
sc = P0["SC"]
J1, J2 = 24 * 49 + 4 * 7 + 2, 63 * 49 + 4 * 7 + 2
s1 = F0[sc, J1].astype(np.float64).std()
s2 = F0[sc, J2].astype(np.float64).std()
w = np.zeros(3136)
w[J1] = 1.0 / s1
w[J2] = -1.0 / s2
z0 = F0.astype(np.float64)[:, [J1, J2]] @ w[[J1, J2]]
base = sc & L0["GND"]
nf = (C0["UP1-4"] | C0["G3+"]) & base
theta = float(np.percentile(z0[nf], 90))
h0 = np.maximum(0.0, z0 - theta)
landfire = C0["LAND"] & base & (h0 > 0)
hmed = float(np.median(h0[landfire]))
c = 1.0 / hmed
print(f"SD c24(4,2) = {s1:.4f}, SD c63(4,2) = {s2:.4f}; theta (p90 of SC-GND UP1-4+G3+) = {theta:.4f}")
print(f"firing call-000 SC-GND LAND rows: {int(landfire.sum())} of {int((C0['LAND'] & base).sum())}; median h = {hmed:.4f}; c = {c:.4f}")
# choose a never-active unit (dead in call 000 and call 001)
alive0 = set(np.load(ROOT / "work/alive_units.npy").tolist())
hid1 = d1["t"]["hidden"].astype(np.float32)
alive1 = set(np.flatnonzero((hid1 > 0).any(0)).tolist())
print("units active in call 001 but not in call 000:", sorted(alive1 - alive0))
wb = load_weights(ROOT / "base.npz")
W9 = wb["9.weight"]
W7 = wb["7.weight"]
dead = [u for u in range(512) if u not in alive0 and u not in alive1]
# prefer the dead unit with the smallest existing 9.weight column (smallest change when the column is replaced)
norms = np.array([np.abs(W9[:, u]).sum() for u in dead])
u = int(dead[int(np.argmin(norms))])
print(f"chosen unit {u}: old |W9 col| sum {np.abs(W9[:, u]).sum():.4f}, old 7.weight row L2 {np.linalg.norm(W7[u]):.4f}, "
      f"old 7.bias {wb['7.bias'][u]:.4f}")
w9col = np.zeros(12)
for a, tw in PAIRS:
    w9col[tw] += c
    w9col[a] -= c
w7row = w.astype(np.float32)
b7 = np.float32(-theta)
np.save(HERE / "ld_w7_row.npy", w7row)
np.save(HERE / "ld_b7.npy", np.array(b7, np.float32))
np.save(HERE / "ld_w9_col.npy", w9col.astype(np.float32))
np.savez(HERE / "ld_unit.npz", unit=u, w7_row=w7row, b7=b7, w9_col=w9col.astype(np.float32), theta=theta, c=c,
         s24=s1, s63=s2, J1=J1, J2=J2)
# candidate network on top of the step-1 weights
wt = load_weights(ROOT / "work/try1.npz")
for k in ("7.weight", "7.bias", "9.weight"):
    wt[k] = wt[k].copy()
wt["7.weight"][u] = w7row
wt["7.bias"][u] = b7
wt["9.weight"][:, u] = w9col.astype(np.float32)
assert all(v.dtype == np.float32 for v in wt.values())
np.savez(HERE / "cand_ld_on_try1.npz", **wt)
dW7 = np.linalg.norm(wt["7.weight"][u] - W7[u])
dW9 = np.linalg.norm(wt["9.weight"][:, u] - W9[:, u])
print(f"edit size vs base for this unit: 7.weight row L2 {dW7:.4f}, 7.bias change {float(b7 - wb['7.bias'][u]):+.4f}, "
      f"9.weight col L2 {dW9:.4f}")
print("w9 column:", np.round(w9col, 4).tolist())
json.dump(dict(unit=u, theta=theta, c=c, s24=s1, s63=s2, w7_nonzero={str(J1): float(w7row[J1]), str(J2): float(w7row[J2])},
               b7=float(b7), w9_col=[float(v) for v in w9col]), open(HERE / "ld_unit.json", "w"), indent=1)
