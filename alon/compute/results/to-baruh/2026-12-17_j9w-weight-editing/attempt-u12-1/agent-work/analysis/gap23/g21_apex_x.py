"""At the APEX23 rows (calls 0-3): Mario x, feet row, the take-off x of the flight, try2's greedy action and Left lead, and
h329 (exact try2 pre-activation). Shows how h329 varies with x and with the take-off position (early 519-537, mid 538-560,
late 561-590), i.e. whether unit 329 could separate early-take-off apexes (brake helps) from mid ones (brake hurts).
Usage: python work/analysis/gap23/g21_apex_x.py"""
import numpy as np
from g23lib import load, HERE, SHORT, HOLDS_L

rowsout = []
seen = set()
for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows, pre, q = c["rows"], c["pre"], c["q"]
    pos = {r: k for k, r in enumerate(rows)}
    ep, xb, st = tr["episode"], tr["x_before"], tr["step"]
    ft, og, js = z["mario_row_bottom"], z["on_ground"].astype(bool), z["jump_start"].astype(bool)
    n = len(ep)
    for k0 in np.flatnonzero(js & (ft >= 66) & (xb >= 480) & (xb <= 585)):
        i = k0 + 1
        while i < n and ep[i] == ep[k0] and not og[i]:
            if 596 <= xb[i] <= 640 and 0 <= ft[i] <= 50 and i in pos:
                k = pos[i]
                key = (int(ep[i]), int(st[i]), int(xb[i]), round(float(pre[k, 329]), 2))
                if key not in seen:
                    seen.add(key)
                    lead = q[k, HOLDS_L].max() - q[k, ~HOLDS_L].max()
                    rowsout.append((call, int(ep[i]), int(st[i]), int(xb[k0]), int(xb[i]), int(ft[i]), SHORT[int(q[k].argmax())],
                                    float(lead), float(max(pre[k, 329], 0)), int(st[i] - st[k0])))
            i += 1
rowsout.sort(key=lambda r: (r[3], r[1], r[2]))
print("call ep step | take-off x | x  ft | k (decisions after take-off) | try2 greedy, Left lead | h329")
for r in rowsout:
    cls = "early" if r[3] <= 537 else ("mid" if r[3] <= 560 else "late")
    print(f"c{r[0]} e{r[1]:2d} s{r[2]:4d} | to {r[3]} {cls:5s} | x {r[4]} ft {r[5]} | k{r[9]:2d} | {r[6]:3s} {r[7]:+5.2f} | {r[8]:5.2f}")
