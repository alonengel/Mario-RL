import sys, numpy as np
sys.path.insert(0, "work")
from util import *
call = int(sys.argv[1]); eps = [int(a) for a in sys.argv[2].split(",")]; x0, x1 = int(sys.argv[3]), int(sys.argv[4])
t = load(call); S = np.load(f"work/S{call}.npy"); M = np.load(f"work/M{call}.npy"); E = np.load(f"work/E{call}.npy")
x = t["x_before"]; ep = t["episode"]; st = t["step"]
SC = 256 / 84.0
for e in eps:
    m = np.flatnonzero((ep == e) & (x >= x0) & (x <= x1))
    print("episode", e, " (step x S act rnd h | enemy: world x, row, score)")
    for i in m:
        en = f"{S[i] + E[i,1]*SC:5.0f} r{int(E[i,0])} s{int(E[i,2])}" if E[i, 2] > 250 else ""
        print(f"  {st[i]:4d} x{x[i]:5d} S{S[i]:6.1f} a{t['action'][i]:2d}{'*' if t['random'][i] else ' '} h{67 - M[i,0]:4.0f} | {en}")
