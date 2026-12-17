"""Which episodes reach the pit area (x >= 950) in calls 0 and 1, and how they end.
Usage: python overview.py"""
import numpy as np
from pitlib import load, SHORT

for call in (0, 1):
    res, tr, z = load(call)
    print(f"=== call {call}: score {res['score']}")
    for r in res["episodes"]:
        e = r["episode"]
        m = np.flatnonzero(tr["episode"] == e)
        xb = tr["x_before"][m]
        far = m[xb >= 950]
        s = ""
        if len(far):
            s = f"  first x>=950 at step {tr['step'][far[0]]} (row {far[0]}), rows in x>=950: {len(far)}, last x_before {xb[-1]}"
        if r["max_x"] >= 950:
            print(f"ep {e:2d} max {r['max_x']:4d} {r['end']:10s} len {r['length']:4d} start {r['start_steps']:2d}{s}")
