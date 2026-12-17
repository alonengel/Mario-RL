import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call, e = sys.argv[1], int(sys.argv[2])
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
t, r = load_trace(call)
idx = np.flatnonzero(t["episode"] == e)
for i in idx:
    s = t["step"][i]
    if s < lo or s > hi: continue
    q = t["q"][i]; o = np.argsort(-q)
    print(f"{s:4d} x={t['x_before'][i]:4d} a={NAMES[t['action'][i]]:4s}{'*' if t['random'][i] else ' '} "
          f"best={NAMES[o[0]]}:{q[o[0]]:.2f} 2nd={NAMES[o[1]]}:{q[o[1]]:.2f} 3rd={NAMES[o[2]]}:{q[o[2]]:.2f}  "
          + " ".join(f"{q[j]:.2f}" for j in range(12)))
