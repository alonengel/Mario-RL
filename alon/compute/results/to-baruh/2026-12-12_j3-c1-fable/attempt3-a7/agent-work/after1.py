import sys, json
import numpy as np
call = int(sys.argv[1]); lo = int(sys.argv[2]); hi = int(sys.argv[3])
t = np.load(f"log/calls/{call:03d}/trace.npz")
res = json.load(open(f"log/calls/{call:03d}/result.json"))
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
for r in res["episodes"]:
    e = r["episode"]
    idx = np.where((ep == e) & (xb >= lo) & (xb <= hi))[0]
    if len(idx) < 3: continue
    s = " ".join(f"{xb[i]}:{act[i]}{'R' if rnd[i] else ''}({q[i,1]-q[i,0]:+.1f})" for i in idx)
    print(f"ep {e:2d} max_x {r['max_x']:4d} | {s}")
