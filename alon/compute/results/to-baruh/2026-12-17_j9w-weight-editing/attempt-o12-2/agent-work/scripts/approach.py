"""Units that switch on in the last decisions before reaching a pipe face (first arrival), vs earlier.
python approach.py CALLDIR[,CALLDIR] XFACE"""
import sys

import numpy as np

XF = int(sys.argv[2])
near, far = [], []
for d in sys.argv[1].split(","):
    t = np.load(f"{d}/trace.npz")
    ep, xb, H = t["episode"], t["x_before"], t["hidden"].astype(np.float32)
    for e in np.unique(ep):
        rows = np.flatnonzero(ep == e)
        xs = xb[rows]
        k = np.flatnonzero(xs >= XF - 1)
        if not len(k):
            continue
        k = k[0]
        for j in range(max(0, k - 2), k):
            near.append(H[rows[j]])
        for j in range(max(0, k - 8), max(0, k - 4)):
            far.append(H[rows[j]])
near, far = np.array(near), np.array(far)
alive = np.flatnonzero(np.concatenate([near, far]).max(0) > 0)
diff = near.mean(0) - far.mean(0)
o = alive[np.argsort(-diff[alive])][:10]
print(f"near (last 2 before first reaching x {XF - 1}): {len(near)}   far (4-8 before): {len(far)}")
for h in o:
    print(f"h{h:3d} near mean {near[:, h].mean():5.1f} (frac>0 {(near[:, h] > 0).mean():.2f})   far mean {far[:, h].mean():5.1f} (frac>0 {(far[:, h] > 0).mean():.2f})")
