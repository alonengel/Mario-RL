"""Overview: games reaching x>=1000 in calls 000 and 001; compact sequence x 900-1160."""
import sys
sys.path.insert(0, "work/scripts")
import numpy as np
from common import NAMES, load_trace

for call in (1, 0):
    t, res = load_trace(call)
    print("call", call, {k: (v.shape, v.dtype) for k, v in t.items()})
    eps = [r for r in res["episodes"] if r["max_x"] >= 1000]
    for r in eps:
        e = r["episode"]
        rows = np.flatnonzero(t["episode"] == e)
        x = t["x_before"][rows]
        print(f"call {call} ep {e:2d} max_x {r['max_x']} end {r['end']} len {r['length']} rows {len(rows)}")
        sel = np.flatnonzero((x >= 900) & (x <= 1160))
        out = []
        for p in sel:
            i = rows[p]
            out.append(f"{p}:{x[p]}:{NAMES[t['action'][i]]}{'*' if t['random'][i] else ''}:{t['q'][i].max():.0f}")
        for k in range(0, len(out), 10):
            print("   " + "  ".join(out[k:k + 10]))
