import sys, json
import numpy as np
sys.path.insert(0, "work")
from mario_pos import mario_rc
call = int(sys.argv[1]); x0=int(sys.argv[2]); x1=int(sys.argv[3])
eps = [int(a) for a in sys.argv[4:]]
t = np.load(f"log/calls/{call:03d}/trace.npz")
ep, st, xb, q, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"], t["picture"]
res = json.load(open(f"log/calls/{call:03d}/result.json"))
for r in res["episodes"]:
    e = r["episode"]
    if eps and e not in eps: continue
    m = np.where((ep == e) & (xb >= x0) & (xb <= x1))[0]
    if len(m) == 0: continue
    print(f"--- ep {e} max_x {r['max_x']}")
    line = []
    for i in m:
        rr, cc = mario_rc(pic[i])
        line.append(f"{xb[i]}:{act[i]}{'R' if rnd[i] else ''}:{q[i,1]-q[i,0]:+.1f}:r{rr}c{cc}")
    for k in range(0, len(line), 9):
        print("   " + "  ".join(line[k:k+9]))
