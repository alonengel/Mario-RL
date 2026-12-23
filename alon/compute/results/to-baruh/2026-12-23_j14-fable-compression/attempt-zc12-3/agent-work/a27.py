import sys, numpy as np
sys.path.insert(0, "work")
from util import *
t = load(1); S = np.load("work/S1.npy"); E = np.load("work/E1.npy")
x = t["x_before"]; ep = t["episode"]; st = t["step"]; C = t["hidden"][:, :32]
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for e, xs in ((24, 722), (22, 722), (3, 898), (10, 898)):
    m = np.flatnonzero((ep == e) & (x == xs))
    m = m[:120]
    c = C[m]
    print(f"episode {e} stuck at x={xs}: {len(m)} frames; code range (max-min) per dim over the period:")
    print("   ", c.max(0) - c.min(0))
    u, s, vt = np.linalg.svd(c - c.mean(0), full_matrices=False)
    print("    singular values:", s[:5], " first-direction score over time (every 3rd):")
    print("   ", (u[:, 0] * s[0])[::3])
