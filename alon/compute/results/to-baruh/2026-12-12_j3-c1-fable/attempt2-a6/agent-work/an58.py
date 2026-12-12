import numpy as np, json
for call in ("001", "002", "004"):
    t = np.load(f"log/calls/{call}/trace.npz"); res = json.load(open(f"log/calls/{call}/result.json"))
    ep = t["episode"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]; H = t["hidden"]
    print("call", call)
    for name, lo, hi, end in (("pit1", 1000, 1050, 1145), ("pit2", 1280, 1332, 1430)):
        for e in res["episodes"]:
            m = np.flatnonzero((ep == e["episode"]) & (x >= lo) & (x <= hi) & r & (a == 1) & (H[:, 0] > 0.05))
            if m.size == 0: continue
            k = np.flatnonzero((ep == e["episode"]) & (x >= x[m[0]]) & (x <= end))
            s = " ".join(f"{x[i]}/{q[i,1]-q[i,0]:+.1f}/{('J' if a[i] else 'o') if r[i] else a[i]}" for i in k[:14])
            print(f"  {name} ep{e['episode']:2d} max{e['max_x']:5d}: random J inside the 'pit far' zone: {s}")
