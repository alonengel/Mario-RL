"""python work/seq.py CALL XLO XHI : per-episode action strings in an x window"""
import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
call, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t = load_call(call)
for r in t["res"]["episodes"]:
    e = r["episode"]
    idx = np.where((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))[0]
    if len(idx) == 0: continue
    s = " ".join(f"{t['x_before'][i]}{'J' if t['action'][i] else '.'}{'*' if t['random'][i] else ''}" for i in idx)
    print(f"ep{e:2d} max{r['max_x']:5d} | {s}")
