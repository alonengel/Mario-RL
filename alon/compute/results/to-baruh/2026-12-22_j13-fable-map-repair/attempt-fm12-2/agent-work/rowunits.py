"""Units tuned to Mario's row (any motion): on-rate by row for awake states, baseline + step-2 traces.
Splits row 10 into standing and the rest."""
import sys

import numpy as np

from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
H, ROW, DROW, BELOW, OK, RK = [], [], [], [], [], []
for call in (0, 2):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    non = (t["hidden"] > 0.05).sum(1)
    H.append(t["hidden"]); ROW.append(L["row"]); DROW.append(L["drow"]); BELOW.append(L["below"]); OK.append(valid & L["ok"] & (non >= 20)); RK.append(rk)
h, row, drow, below, ok, rk = (np.concatenate(v) for v in (H, ROW, DROW, BELOW, OK, RK))
th = 0.5
target = int(sys.argv[1]) if len(sys.argv) > 1 else 9
air = ok & ~below
tgt = air & (row == target) & (drow >= 0)          # in the air in the target row, not rising
tgt_rise = air & (row == target) & (drow < 0)
floor = ok & below & (row == 10)
other_air = air & (row != target)
print(f"target row {target}: not rising n={tgt.sum()}, rising n={tgt_rise.sum()}, standing on the floor n={floor.sum()}, air in other rows n={other_air.sum()}")
on = lambda m: (h[m] > th).mean(0)
score = on(tgt) - np.maximum(on(floor), on(air & (row <= target - 2)))
print("unit | on: target-not-rising target-rising floor | on by row 4..10 (air) | mean act target")
for u in np.argsort(-score)[:14]:
    byrow = " ".join(f"{np.mean(h[air & (row == r), u] > th):.2f}" for r in range(4, 11))
    print(f"{u:4d} | {on(tgt)[u]:.2f} {on(tgt_rise)[u]:.2f} {on(floor)[u]:.2f} | {byrow} | {h[tgt, u].mean():.2f}")
