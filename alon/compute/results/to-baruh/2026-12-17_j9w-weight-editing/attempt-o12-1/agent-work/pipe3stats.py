import numpy as np, json, sys
sys.path.insert(0, "work")
from common import *
for call in sys.argv[1:]:
    t, r = load_trace(call)
    ep, x = t["episode"], t["x_before"]
    reached, passed, died_at, waits = 0, 0, 0, []
    for e in range(30):
        idx = np.flatnonzero(ep == e)
        xs = x[idx]
        at = np.flatnonzero(xs >= 715)
        if len(at) == 0: continue
        reached += 1
        first = at[0]
        after = np.flatnonzero(xs >= 740)
        if len(after):
            passed += 1; waits.append(after[0] - first)
        else:
            died_at += 1
    print(f"call {call}: reached pipe3 {reached}, passed {passed}, failed there {died_at}, decisions from x>=715 to x>=740: median {np.median(waits):.0f} mean {np.mean(waits):.0f} max {max(waits)}")
    for lo, hi, nm in [(880, 900, "pipe4")]:
        reached, passed, waits = 0, 0, []
        for e in range(30):
            idx = np.flatnonzero(ep == e); xs = x[idx]
            at = np.flatnonzero(xs >= lo)
            if len(at) == 0: continue
            reached += 1
            after = np.flatnonzero(xs >= 925)
            if len(after): passed += 1; waits.append(after[0] - at[0])
        print(f"          {nm}: reached {reached} passed {passed} wait median {np.median(waits) if waits else -1:.0f} max {max(waits) if waits else -1}")
