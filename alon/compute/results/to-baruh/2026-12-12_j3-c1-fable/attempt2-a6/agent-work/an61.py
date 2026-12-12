import numpy as np, json, sys
sys.path.insert(0, "work")
from goomba_det import goomba_cols
call = sys.argv[1]; lo, hi = int(sys.argv[2]), int(sys.argv[3])
t = np.load(f"log/calls/{call}/trace.npz"); res = json.load(open(f"log/calls/{call}/result.json"))
ep = t["episode"]; x = t["x_before"]; a = t["action"]; r = t["random"]; P = t["picture"]; q = t["q"]
for e in res["episodes"]:
    m = np.flatnonzero((ep == e["episode"]) & (x >= lo) & (x <= hi))
    if m.size == 0: continue
    s = ""; last = None
    for i in m:
        act = ("J" if a[i] else "o") if r[i] else str(a[i])
        g = [c for c in goomba_cols(P[i]) if c >= 44]
        mark = "*" if x[i] == last else ""
        s += f"{x[i]}{mark}{act}{'g'+str(g[0]) if g else ''} "
        last = x[i]
    print(f"ep{e['episode']:2d} max{e['max_x']:5d}: {s}")
