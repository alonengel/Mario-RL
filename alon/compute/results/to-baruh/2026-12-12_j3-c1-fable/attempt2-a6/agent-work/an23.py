import numpy as np, json, sys
sys.path.insert(0, "work")
from mario_det import mario_bottom
from goomba_det import goomba_cols
call = sys.argv[1]; x0 = int(sys.argv[2]); x1 = int(sys.argv[3]); eps = [int(v) for v in sys.argv[4].split(",")]
t = np.load(f"log/calls/{call}/trace.npz")
ep = t["episode"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]; P = t["picture"]
for e in eps:
    m = np.flatnonzero((ep == e) & (x >= x0) & (x <= x1))
    out = []
    for i in m:
        b = mario_bottom(P[i]); h = "?" if b < 0 else str(71-b)
        act = ("J" if a[i] else "o") if r[i] else str(a[i])
        g = [c for c in goomba_cols(P[i]) if c > 30]
        out.append(f"{x[i]}/h{h}/g{','.join(map(str,g))}/{q[i,1]-q[i,0]:+.1f}/{act}")
    print(f"ep{e:2d}: " + " ".join(out))
