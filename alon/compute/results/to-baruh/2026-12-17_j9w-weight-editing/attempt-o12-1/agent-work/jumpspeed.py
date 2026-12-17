import numpy as np, sys
sys.path.insert(0, "work")
from common import *
HOLD = np.array([0,0,1,0,1,1,0,1,0,1,0,0], bool)
for call in sys.argv[1:]:
    t, r = load_trace(call)
    ep, x, a, rnd = t["episode"], t["x_before"], t["action"], t["random"]
    res = {2: [], 4: []}
    for i in range(1, len(ep) - 9):
        if ep[i] != ep[i - 1] or ep[i + 9] != ep[i]: continue
        if HOLD[a[i - 1]] or a[i] not in (2, 4): continue
        # previous decisions moving at full speed (x increased ~12 per step)
        if not (x[i] - x[i - 1] >= 11 and x[i - 1] - x[i - 2] >= 11): continue
        # following 6 decisions keep A held, right direction (RA or RAB), no random
        nxt = a[i + 1:i + 7]
        if not np.all(np.isin(nxt, [2, 4])) or rnd[i:i + 7].any(): continue
        res[a[i]].append(x[i + 7] - x[i])
    for k, v in res.items():
        v = np.array(v)
        if len(v): print(call, f"jump start with {NAMES[k]}: n={len(v)} mean dx over 7 decisions={v.mean():.1f} min={v.min()} pct10={np.percentile(v, 10):.0f}")
