import sys, numpy as np
sys.path.insert(0, "work")
from util import *
calls = [int(a) for a in sys.argv[1:]]
for call in calls:
    t = load(call); S = np.load(f"work/S{call}.npy")
    x = t["x_before"]; ep = t["episode"]
    same = np.r_[False, ep[1:] == ep[:-1]]
    dx = np.r_[0, x[1:] - x[:-1]]; dx[~same] = 0
    run = dx >= 11
    print("call", call, "x - S for running frames, by camera region (median, 10%, 90%, n):")
    for a in range(0, int(S.max()) + 1, 100):
        m = run & (S >= a) & (S < a + 100)
        if m.sum() >= 3:
            v = (x - S)[m]
            print(f"   S {a:4d}-{a+100:4d}: {np.median(v):6.1f} {np.percentile(v,10):6.1f} {np.percentile(v,90):6.1f}  n={m.sum()}")
    # stuck scenes: x constant for >= 5 decisions
    print("   stuck positions (x: camera range, episodes):")
    for xs in np.unique(x):
        m = (x == xs) & (dx == 0)
        if m.sum() >= 60:
            print(f"      x={xs}: S {S[m].min():.0f}..{S[m].max():.0f} (median {np.median(S[m]):.0f}), frames {m.sum()}, episodes {len(np.unique(ep[m]))}")
