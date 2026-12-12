import numpy as np, json, sys
call = sys.argv[1]; x0=int(sys.argv[2]); x1=int(sys.argv[3])
t = np.load(f"log/calls/{call}/trace.npz")
res = json.load(open(f"log/calls/{call}/result.json"))
ep = t["episode"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]
for e in res["episodes"]:
    m = np.flatnonzero((ep == e["episode"]) & (x>=x0) & (x<=x1))
    if m.size==0: continue
    s = ""
    for i in m:
        c = str(a[i])
        if r[i]: c = "J" if a[i] else "o"
        s += c
    print(f"ep{e['episode']:2d} max{e['max_x']:5d} x{x[m[0]]:5d}: {s}")
    dq = q[m,1]-q[m,0]
    print("      dq:", " ".join(f"{v:+.0f}" for v in dq))
