import sys, json
import numpy as np
call = sys.argv[1]; eps = [int(e) for e in sys.argv[2].split(",")]; x0, x1 = int(sys.argv[3]), int(sys.argv[4])
t = np.load(f"log/calls/{call}/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
names = ["NOOP","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","D","U"]
for e in eps:
    idx = np.flatnonzero(ep == e)
    sel = [i for i in idx if x0 <= xb[i] <= x1]
    if not sel: continue
    i0, i1 = sel[0], sel[-1]
    print(f"--- ep {e}, steps {st[i0]}..{st[i1]}")
    for i in range(i0, i1 + 1):
        qs = q[i]; o = np.argsort(-qs)
        print(f"  s{st[i]:4d} x{xb[i]:5d} {names[act[i]]:6s}{'*' if rnd[i] else ' '} maxQ {qs.max():7.2f} gap {qs[o[0]]-qs[o[1]]:6.2f} 2nd {names[o[1]]}")
