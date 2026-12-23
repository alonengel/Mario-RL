"""More alignment iterations for a call, starting from saved camera positions (all listed calls are refined)."""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from track import *
from proc import *
calls = [int(a) for a in sys.argv[2:]]; iters = int(sys.argv[1])
ts = [load(c) for c in calls]; Ss = [np.load(f"work/S{c}.npy") for c in calls]
P, cnt = pano_all(ts, Ss)
def edge_test():
    t, S = ts[-1], Ss[-1]
    m = np.flatnonzero(t["x_before"] == 898)
    vals = []
    for i in m[::7]:
        row = t["picture"][i][60].astype(int)
        j = np.flatnonzero((row[25:70] > 150))
        if len(j): vals.append(S[i] + (25 + j[0]) * SC)
    return np.std(vals), len(vals)
print("pipe-4 edge consistency (std of world position, n):", edge_test())
for it in range(iters):
    for j in range(len(ts)):
        Ss[j] = estimate(ts[j], P, P.shape[1])
    P, cnt = pano_all(ts, Ss)
    print("iteration", it, "edge std:", edge_test(), flush=True)
for c, S in zip(calls, Ss): np.save(f"work/S{c}.npy", S)
np.save("work/P_all.npy", P)
