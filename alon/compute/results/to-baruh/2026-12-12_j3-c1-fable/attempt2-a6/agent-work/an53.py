import numpy as np, sys, json
sys.path.insert(0, "work")
from goomba_det import goomba_cols
for call in ("002", "003"):
    t = np.load(f"log/calls/{call}/trace.npz"); res = json.load(open(f"log/calls/{call}/result.json"))
    ep = t["episode"]; x = t["x_before"]; a = t["action"]; r = t["random"]; P = t["picture"]; q = t["q"]; dq = q[:, 1] - q[:, 0]
    h = np.load(f"work/h_{call}.npy") if call == "002" else None
    print("call", call, ": games in x 799-840: goomba ahead (col 44-62)? and actions")
    for e in res["episodes"]:
        m = np.flatnonzero((ep == e["episode"]) & (x >= 792) & (x <= 842))
        if m.size == 0: continue
        s = ""
        for i in m:
            g = [c for c in goomba_cols(P[i]) if 44 <= c <= 62]
            act = ("J" if a[i] else "o") if r[i] else str(a[i])
            s += f"{x[i]}{'G' if g else '.'}{act} "
        print(f"  ep{e['episode']:2d} max{e['max_x']:5d}: {s}")
