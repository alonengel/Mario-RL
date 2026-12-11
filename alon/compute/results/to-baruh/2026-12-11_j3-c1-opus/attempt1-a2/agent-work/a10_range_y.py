import numpy as np, json, sys
call = sys.argv[1]; lo, hi = int(sys.argv[2]), int(sys.argv[3])
t = dict(np.load(f"log/calls/{call}/trace.npz")); r = json.load(open(f"log/calls/{call}/result.json"))
top = np.load(f"work/top_{call}.npy")
ep = t["episode"]; x = t["x_before"]; q = t["q"]; a = t["action"]; rnd = t["random"]
dq = q[:, 1] - q[:, 0]
for e in r["episodes"]:
    idx = np.flatnonzero((ep == e["episode"]) & (x >= lo) & (x <= hi))
    if len(idx) == 0: continue
    s = " ".join(f"{x[i]}:{'R' if rnd[i] else ''}{a[i]}({dq[i]:+.1f}){'' if np.isnan(top[i]) else int(top[i])}" for i in idx)
    print(f"ep {e['episode']:2d} max {e['max_x']:4d}: {s}")
