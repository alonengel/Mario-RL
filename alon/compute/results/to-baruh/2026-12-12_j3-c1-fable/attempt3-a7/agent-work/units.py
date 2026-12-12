import sys
import numpy as np
call = int(sys.argv[1]); e = int(sys.argv[2]); x0 = int(sys.argv[3]); x1 = int(sys.argv[4]); units = [int(u) for u in sys.argv[5].split(",")]
t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz")
ep, xb, q, act, rnd, hid, st = t["episode"], t["x_before"], t["q"], t["action"], t["random"], t["hidden"], t["step"]
m = np.where((ep == e) & (xb >= x0) & (xb <= x1))[0]
last = None
for i in m:
    key = (xb[i], act[i], tuple(np.round(hid[i, units].astype(float), 1)))
    if key == last: continue
    last = key
    print(f"s{st[i]} x{xb[i]} pl{p['pl'][i]} pr{p['pr'][i]} d{q[i,1]-q[i,0]:+.1f} a{act[i]}{'R' if rnd[i] else ''} units " + " ".join(f"{hid[i,u]:.1f}" for u in units))
