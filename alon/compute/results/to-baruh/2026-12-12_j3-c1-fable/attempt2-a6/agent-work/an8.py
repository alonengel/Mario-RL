import numpy as np, json, sys
sys.path.insert(0, "work")
from mario_det import mario_bottom
call = sys.argv[1]; x0=int(sys.argv[2]); x1=int(sys.argv[3])
t = np.load(f"log/calls/{call}/trace.npz")
ep = t["episode"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]
res = json.load(open(f"log/calls/{call}/result.json"))
for e in res["episodes"]:
    m = np.flatnonzero((ep == e["episode"]) & (x>=x0) & (x<=x1))
    if m.size==0: continue
    out = []
    for i in m:
        b = mario_bottom(t["picture"][i]); h = "?" if b < 0 else str(71-b)
        act = ("J" if a[i] else "o") if r[i] else str(a[i])
        out.append(f"{x[i]}/{h}/{q[i,1]-q[i,0]:+.1f}/{act}")
    print(f"ep{e['episode']:2d} max{e['max_x']:5d}: " + " ".join(out))
