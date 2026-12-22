"""Outcome of every take-off that had an enemy ahead in Mario's row: enemy columns, ceiling, peak, died?
    python work/hopstats.py CALL
Statistics of recorded games only."""
import sys
from collections import defaultdict
import numpy as np
A_ACTIONS = [2, 4, 5, 7, 9]
t = np.load(f"log/calls/{int(sys.argv[1]):03d}/trace.npz")
ep, pic, x, act, rnd = t["episode"], t["picture"], t["x_before"], t["action"], t["random"]
def feet(m):
    rr, cc = np.nonzero(m == 3)
    if len(rr) == 0: return None
    i = int(np.argmax(rr)); return int(rr[i]), int(cc[i])
rows = []
for e in np.unique(ep):
    idx = np.flatnonzero(ep == e)
    ft = [feet(pic[i]) for i in idx]
    for k in range(1, len(idx) - 1):
        f = ft[k]
        if f is None or ft[k + 1] is None: continue
        r, c = f
        m = pic[idx[k]]
        if r > 10 or m[r + 1, c] != 1: continue
        a_now = act[idx[k]] in A_ACTIONS
        if not a_now or ft[k + 1][0] >= r: continue           # not a take-off
        if ft[k - 1] is not None and ft[k - 1][0] != r: continue
        en = [d for d in range(1, 8) if c + d < 16 and m[r, c + d] == 2]
        if not en: continue
        ceil = [d for d in range(0, 4) if r >= 3 and c + d < 16 and m[r - 3, c + d] == 1]
        j = k + 1; peak = 0
        while j < len(idx) and ft[j] is not None and not (ft[j][0] == r and pic[idx[j]][r + 1, ft[j][1]] == 1 and j > k + 1):
            peak = max(peak, r - ft[j][0]); j += 1
        dur = j - k
        left = len(idx) - 1 - k
        died = left <= dur + 3 and e in DIED if (DIED := globals().get("DIED")) else left <= dur + 3
        rows.append((int(e), int(t["step"][idx[k]]), int(x[idx[k]]), en, ceil, peak, dur, bool(rnd[idx[k]]), left <= dur + 3))
print("ep step x enemy_dc ceiling_dc peak dur random died_soon")
for r in rows: print(*r)
