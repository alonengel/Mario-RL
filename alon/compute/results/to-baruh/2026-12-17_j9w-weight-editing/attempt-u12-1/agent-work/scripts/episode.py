"""Print the decisions of one episode. Usage: python episode.py CALL EP [FROM] [TO]"""
import sys
import numpy as np
from util import load_call, NAMES

call, e = int(sys.argv[1]), int(sys.argv[2])
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
res, tr = load_call(call)
m = np.flatnonzero(tr["episode"] == e)
print(res["episodes"][e])
for i in m:
    s = tr["step"][i]
    if not (lo <= s < hi):
        continue
    q = tr["q"][i]
    order = np.argsort(-q)
    top = " ".join(f"{NAMES[a]}={q[a]:.3f}" for a in order[:4])
    print(f"step {s:4d} x {tr['x_before'][i]:4d} act {NAMES[tr['action'][i]]:6s}{'*' if tr['random'][i] else ' '} | {top} | gap {q[order[0]]-q[order[1]]:.3f}")
