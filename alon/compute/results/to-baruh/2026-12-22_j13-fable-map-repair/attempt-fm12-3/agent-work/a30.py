"""What makes the landing features fire when Mario is in the air? show examples + per-feature breakdown."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); ok = L["ok"]
t, _ = load_trace(0); d = describe_all(t)
s, valid = stacks(t); sk = s[keepidx]
r0, r1, r2, r3 = rows.T
F = {"58@63": c3[:, 58, 6, 3], "23@64": c3[:, 23, 6, 4], "44@64": c3[:, 44, 6, 4], "0@63": c3[:, 0, 6, 3], "24@64": c3[:, 24, 6, 4]}
U = sum(F.values())
m = ok & (r3 <= 8) & (U > 1)
print("air (row<=8) states with U12>1:", m.sum(), "of", (ok & (r3 <= 8)).sum())
# what is in the ground-level region (rows 10-12, cols 4-10) in those states?
reg = sk[:, :, 10:13, 4:11]
has_enemy = (reg == 2).any(axis=(1, 2, 3))
has_gap = (sk[:, 3, 11, 4:11] == 0).any(axis=1)
has_solid10 = (sk[:, 3, 10, 4:11] == 1).any(axis=1)
print("  with enemy in rows 10-12, cols 4-10 (any frame):", has_enemy[m].mean(), " (base rate in air states:", has_enemy[ok & (r3 <= 8)].mean(), ")")
print("  with pit under cols 4-10:", has_gap[m].mean(), " (base rate:", has_gap[ok & (r3 <= 8)].mean(), ")")
print("  with solid at row 10 cols 4-10:", has_solid10[m].mean(), " (base rate:", has_solid10[ok & (r3 <= 8)].mean(), ")")
for name, v in F.items():
    mm = ok & (r3 <= 8) & (v > 0.5)
    print(f"  {name}: fires (>0.5) in {mm.sum()} air states; enemy {has_enemy[mm].mean():.2f} pit {has_gap[mm].mean():.2f} solid10 {has_solid10[mm].mean():.2f}")
rng = np.random.default_rng(0)
for i in rng.choice(np.flatnonzero(m), 5, replace=False):
    print(f"\nidx {keepidx[i]} ep {t['episode'][keepidx[i]]} step {t['step'][keepidx[i]]} x {t['x_before'][keepidx[i]]} U {U[i]:.2f} | " + " ".join(f"{k}={v[i]:.2f}" for k, v in F.items()))
    print(show_side([sk[i, f] for f in range(4)]))
