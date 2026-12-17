"""Empirical jump trajectories from all recorded ground take-offs at full speed (calls 0-3).
A take-off = state jump_start at row i with dx_prev >= 11 (running), Mario reliable. Hold k = number of consecutive
A-holding actions from the take-off decision. Only jumps with no Left action and no random action during the first
8 decisions, x < 1300 or x > 1424 (outside pipes' faces is not checked; we take the median), and with the feet row
found at every step until the landing.
Prints, per hold length (1..7+), the median feet row at k = 0..13 decisions after the take-off decision and the median
x advance, and the flight length (first k >= 2 with the feet row back at 70-74).
Usage: python work/analysis/pairs/a08_jump_traj.py"""
import numpy as np
from pairlib import load, A_ACT, L_ACT

K = 14
traj = {h: [] for h in range(1, 9)}
adv = {h: [] for h in range(1, 9)}
fl = {h: [] for h in range(1, 9)}
for call in range(4):
    res, tr, z = load(call)
    ep, st, x = tr["episode"], tr["step"], tr["x_before"].astype(float)
    act, rnd = tr["action"], tr["random"]
    ft = z["mario_row_bottom"].astype(float)
    js = np.flatnonzero(z["jump_start"].astype(bool) & (z["dx_prev"] >= 11))
    for i in js:
        if i + K >= len(ep) or ep[i + K] != ep[i] or st[i + K] != st[i] + K:
            continue
        seg = slice(i, i + K + 1)
        if np.isin(act[i:i + 8], L_ACT).any() or rnd[i:i + 8].any():
            continue
        if not (ft[i] >= 70 and ft[i] <= 74):
            continue  # ground take-off only (feet at ground level)
        h = 0
        while h < K and act[i + h] in A_ACT:
            h += 1
        h = min(h, 8)
        if h < 1:
            continue
        f = ft[seg].copy()
        f[f < 0] = np.nan
        land = next((k for k in range(2, K + 1) if 70 <= f[k] <= 74), None)
        traj[h].append(f)
        adv[h].append(x[seg] - x[i])
        fl[h].append(land if land is not None else np.nan)
for h in range(1, 9):
    if not traj[h]:
        continue
    T = np.array(traj[h])
    Ad = np.array(adv[h])
    med = np.nanmedian(T, 0)
    print(f"hold {h}{'+' if h == 8 else ''}: n {len(T):3d}, flight (decisions) median {np.nanmedian(fl[h]):.0f} "
          f"(q25 {np.nanpercentile(fl[h], 25):.0f}, q75 {np.nanpercentile(fl[h], 75):.0f})")
    print("   feet row k=0..13: " + " ".join(f"{v:4.0f}" for v in med))
    print("   x advance       : " + " ".join(f"{v:4.0f}" for v in np.nanmedian(Ad, 0)))
