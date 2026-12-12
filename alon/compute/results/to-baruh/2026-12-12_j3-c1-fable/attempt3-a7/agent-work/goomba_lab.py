import sys
import numpy as np
sys.path.insert(0, "work")
from goomba import goomba_cols
for call in [int(c) for c in sys.argv[1].split(",")]:
    t = np.load(f"log/calls/{call:03d}/trace.npz")
    pic = t["picture"]; xb = t["x_before"]
    N = len(pic)
    G = np.full((N, 4), -1.0)
    for i in range(N):
        g = goomba_cols(pic[i])[:4]
        G[i, :len(g)] = g
    np.save(f"work/goomba_{call:03d}.npy", G)
    has = (G[:, 0] >= 0)
    print("call", call, "frames with goomba", has.sum(), "of", N, "| x bins:", {int(b): int(n) for b, n in zip(*np.unique((xb[has] // 100) * 100, return_counts=True))})
