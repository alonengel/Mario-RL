import numpy as np, json
for call in ("000", "001", "002", "003", "004", "006"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); r = json.load(open(f"log/calls/{call}/result.json"))
    feet = np.load(f"work/feet_{call}.npy")
    ep = t["episode"]; x = t["x_before"]; a = t["action"]; rnd = t["random"]; q = t["q"]; dq = q[:, 1] - q[:, 0]
    for e in range(30):
        m = (ep == e) & (x >= 1428) & (x <= 1530)
        if m.sum() < 3: continue
        mx = r["episodes"][e]["max_x"]
        ok = "PASS" if mx > 1530 else "DIED"
        idx = np.flatnonzero(m)
        s = "".join(("R" if rnd[i] else "") + ("^" if a[i] else "_") + ("" if np.isnan(feet[i]) else ("g" if feet[i] >= 70 else "a")) + " " for i in idx)
        print(f"{call} ep{e:2d} {ok} max {mx:4d} x0 {x[idx[0]]}: {s}")
