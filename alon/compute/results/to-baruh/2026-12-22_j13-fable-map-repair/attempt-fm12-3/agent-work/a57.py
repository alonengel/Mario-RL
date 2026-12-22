"""Second staircase (x 2300..2520): per episode the sequence of (x, row, col, action) from the last ground-level frame to the end.  usage: a57.py CALL"""
import sys
import numpy as np
from common import *
from desc import describe_all
call = int(sys.argv[1])
t, r = load_trace(call); d = describe_all(t)
res = {e["episode"]: e for e in r["episodes"]}
for e in range(30):
    idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= 2380) & (t["x_before"] <= 2500))
    if len(idx) == 0: continue
    out = res[e]["max_x"]
    seq = []
    for i in idx[:40]:
        g = "g" if d["ground"][i] else "a"
        seq.append(f"{t['x_before'][i]}/{d['mr'][i]}{g}/{ACT[t['action'][i]]}{'*' if t['random'][i] else ''}")
    print(f"ep {e:2d} max_x {out}: " + "  ".join(seq[:26]))
