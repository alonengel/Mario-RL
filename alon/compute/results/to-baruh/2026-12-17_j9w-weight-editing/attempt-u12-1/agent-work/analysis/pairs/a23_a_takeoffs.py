"""Does a take-off with action A alone (no direction) keep the running speed? All recorded ground take-offs (state
jump_start) at full speed (dx_prev >= 10) in calls 0-3, grouped by the take-off action: dx of the take-off decision and
the next 3 decisions, and the feet rows (k = 0..4).
Usage: python work/analysis/pairs/a23_a_takeoffs.py"""
import numpy as np
from pairlib import load, short

rows = {a: [] for a in (2, 4, 5, 7, 9)}
for call in range(4):
    res, tr, z = load(call)
    ep, st = tr["episode"], tr["step"]
    for i in np.flatnonzero(z["jump_start"].astype(bool) & (z["dx_prev"] >= 10)):
        a = int(tr["action"][i])
        if a not in rows or i + 4 >= len(ep) or ep[i + 4] != ep[i] or st[i + 4] != st[i] + 4:
            continue
        rows[a].append((z["dx"][i:i + 4], z["mario_row_bottom"][i:i + 5], tr["action"][i + 1:i + 4]))
for a, lst in rows.items():
    if not lst:
        continue
    dx = np.array([r[0] for r in lst], float)
    ft = np.array([r[1] for r in lst], float)
    ft[ft < 0] = np.nan
    print(f"take-off {short(a):3s}: n {len(lst):3d}; median dx k0..k3 {np.nanmedian(dx, 0)}; median feet k0..k4 {np.nanmedian(ft, 0)}")
    if a == 5:
        for d, f, nxt in lst:
            print(f"    dx {d} feet {f} next actions {[short(v) for v in nxt]}")
