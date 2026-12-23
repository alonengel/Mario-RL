import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=250, suppress=True, precision=0)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = load_trace(call)
loc = np.load(f"work/loc{call:03d}.npy"); s = np.load(f"work/s{call:03d}.npy")
ep, x, st, act, rnd = t["episode"], t["x_before"], t["step"], t["action"], t["random"]
h = (72 - loc[:, 0]) * 240 / 84   # feet height above the ground top, screen px
A = np.isin(act, (2, 4, 5, 7, 9))
for e in [int(a) for a in sys.argv[2:]]:
    m = np.flatnonzero(ep == e)
    print(f"--- episode {e}: step | x | s | height | A | random | action | trackscore")
    for i in m:
        print(f"{st[i]:4d} {x[i]:5d} {s[i]:6.0f} {h[i]:5.0f} {'A' if A[i] else '.'} {'r' if rnd[i] else ' '} {act[i]:2d} {loc[i,2]:5.1f}")
